import argparse

from collections import defaultdict

from contextlib import ExitStack, closing

from dataclasses import asdict

import json

from pathlib import Path

import re

import shutil

import subprocess

import time

import traceback

import numpy as np

from ansys_simulation_agent import storage

from ansys_simulation_agent.apdl_bpr_r2.logs import StreamingLogs

from ansys_simulation_agent.apdl_bpr_r3.job_exit import EXIT_CONFIRM_SECONDS, TrackedJob

from ansys_simulation_agent.apdl_bpr_r3.progress import native_counts

from ansys_simulation_agent.apdl_bpr_r3.resident import ResidentReader

from ansys_simulation_agent.apdl_bpr_r3.runner import native_environment, observe_license, ready_preflight

from ansys_simulation_agent.apdl_bpr_r3.supervisor import ResidentSupervisor

from ansys_simulation_agent.apdl_bpr_r3.worker import result_header

from ansys_simulation_agent.apdl_platform.paths import project_path

from ansys_simulation_agent.apdl_platform_smp import runner as smp

from ansys_simulation_agent.apdl_platform_smp.evidence import Monitor, read_closed, read_json, sha

from ansys_simulation_agent.apdl_platform_smp.surface import SurfaceCase, need

from ansys_simulation_agent.apdl_platform_smp.surface_run import vector

from .decks import CLOCKS, ROLLING


from .state import commit_checkpoint, committed_record, published, read_checkpoint

class TimedMonitor(Monitor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.protection_seconds = defaultdict(float)

    def publish(self, path, role, expected_sha256=None, expected_identity=None):
        start = time.monotonic()
        result = super().publish(path, role, expected_sha256, expected_identity)
        self.protection_seconds[role] += time.monotonic()-start
        return result

def clock_vector(monitor, path, size, *, times=None):
    raw, pin = read_closed(path, monitor.work)
    values = np.array([float(part) for part in raw.split()])
    need(values.shape == (size,) and np.isfinite(values).all() and (np.diff(values[:times]) >= 0).all(),
         f"Malformed native wall-clock trace: {path.name}")
    monitor.publish(path, "NATIVE_STAGE_CLOCK", pin["sha256"], pin["identity"])
    return values

def result_stamp(monitor):
    path = monitor.work/f"{ROLLING}.rth"
    if not path.exists():
        return None
    one = monitor.boundary.check(path)
    stat = path.stat(follow_symlinks=False)
    two = monitor.boundary.check(path)
    need(one.identity == two.identity and stat.st_size == one.size == two.size,
         "Rolling result changed during read-only identification")
    return one.identity, stat.st_mtime_ns, one.size

class ThermalWindow(ResidentSupervisor):
    def __init__(self, case, work, rows, limit, logs, worker, release, release_sha):
        super().__init__(case, work, rows, limit, logs, worker)
        self.release, self.release_sha = release, release_sha
        self.first, self.last = (release["window"][p] for p in ("first", "last"))
        self.checkpoints = set(release["checkpoint_steps"])
        self.records, self.recovery_points, self.native_timing = [], [], []
        self.launch_claim = None
        self.stamp_before = None

    def accept_pre(self, monitor, path, data, pin):
        super().accept_pre(monitor, path, data, pin)
        if self.release["compact"]:
            self.stamp_before = result_stamp(monitor)

    def accept_post(self, monitor, path, data, pin, row):
        sample = clock_vector(monitor, self.work/f'clock{row["tag"]}.txt', len(CLOCKS)+1, times=len(CLOCKS))
        need(sample[-1] == self.release["backend"]["threads"], "MAPDL did not use the requested SMP core count")
        clocks = dict(zip(CLOCKS, sample[:-1], strict=True))
        if self.release["compact"]:
            stamp = result_stamp(monitor)
            need(stamp is not None and stamp[2] > 0 and stamp != self.stamp_before,
                 f"The rolling native result was not freshly written at {row['tag']}")
            h = result_header(self.work/f"{ROLLING}.rth")
            need(result_stamp(monitor) == stamp and
                 (h["PrecKey"], h["nsets"], h["nnod"], h["nelm"]) ==
                 (0, 1, self.case.mesh.node_count, len(self.case.conn)+row["face_count"]),
                 f"The rolling native result does not identify the current step at {row['tag']}")
        timing = super().accept_post(monitor, path, data, pin, row)
        self.native_timing.append({"step": self.step, "raw_wall_ticks": clocks, "observed_SMP_threads": int(sample[-1]),
            "model_input_s": 3600*(clocks["M1"]-clocks["M0"]),
            "exposed_boundary_input_s": 3600*(clocks["F1"]-clocks["M1"]),
            "activation_seed_sources_s": 3600*(clocks["L1"]-clocks["F1"]),
            "pre_wait_and_read_ack_s": 3600*(clocks["A1"]-clocks["A0"]),
            "solve_including_internal_io_s": 3600*(clocks["S1"]-clocks["S0"]),
            "finish_save_and_set_s": 3600*(clocks["E0"]-clocks["S1"]),
            "temp_export_and_checkpoint_copy_s": 3600*(clocks["E1"]-clocks["E0"])})
        return timing

    def poll(self, monitor):
        if self.step > self.last:
            return True
        step = self.step
        super().poll(monitor)
        if self.step != step:
            self.records.append(committed_record(monitor, self.case, step, self.launch_claim))
            if step in self.checkpoints:
                self.recovery_points.append(commit_checkpoint(
                    monitor, self, self.release["model"], self.release_sha, self.records))
        return self.step > self.last

def progress(supervisor, monitor, release):
    counts = native_counts(monitor.work/"batch2a.out", release["resources"]["log_review_bytes"],
                           lease=monitor.boundary, work_limit=release["resources"]["working_bytes"])
    first = release["window"]["first"]
    exported = set(supervisor.exported_steps) if supervisor else set()
    verified = [r["step"] for r in supervisor.receipts if r["step"] >= first and r["physical_enthalpy_pass"]] if supervisor else []
    acked = []
    err = None
    with (monitor.evidence/"LIFECYCLE.jsonl").open(encoding="utf-8") as events:
        for line in events:
            val = json.loads(line)
            if val.get("event") == "ACK_STRICT_PUBLICATION_COMPLETE" and val.get("phase") == "POST":
                need(val["step"] == first+len(acked), "Noncontiguous native POST evidence")
                acked.append(val["step"])
    if supervisor and first+len(acked) <= supervisor.last:
        tag = supervisor.case.tag(first+len(acked))
        ready, raw = monitor.work/f"post{tag}.flag", monitor.work/f"t{tag}.txt"
        if ready.is_file() and raw.is_file():
            try:
                mark, _ = read_closed(ready, monitor.work, publication=f"POST_READY_{tag}")
                if mark is not None:
                    vector(read_closed(raw, monitor.work)[0], supervisor.case.mesh.node_count)
                    exported.add(first+len(acked))
            except (OSError, ValueError, RuntimeError) as exc:
                err = str(exc)
    return {**counts, "native_exported_step_numbers": sorted(exported), "scientifically_verified_steps": verified,
            "committed_POST_steps": acked, "outstanding_export_error": err}
