"""Drive the frozen BPR step protocol using protected independent readback."""

import time

import numpy as np

from ansys_simulation_agent.apdl_platform_smp.evidence import read_closed, write_json
from ansys_simulation_agent.apdl_platform_smp.surface import need
from ansys_simulation_agent.apdl_platform_smp.surface_run import SurfaceSupervisor, vector
from .reader import read_protected_result


EARLY_CHECKPOINTS = frozenset((1, 2, 3))


def checkpoint_required(row, steps):
    return row["checkpoint"] or row["step"] in EARLY_CHECKPOINTS or row["step"] == steps


class BprSupervisor(SurfaceSupervisor):
    def __init__(self, case, work, timeline, ack_limit, logs):
        super().__init__(case, work, timeline, ack_limit)
        self.logs = logs
        self.pre_receipt = None
        self.times = []
        self.pre_ack_ready = None

    def accept_pre(self, monitor, path, data, pin):
        live = vector(data, len(self.case.conn))
        need(np.isin(live, [-1., 1.]).all() and np.array_equal(live == 1., self.current),
             "Native LIVE vector disagrees with the signed boundary state")
        self.pre_receipt = monitor.publish(path, "NATIVE_PRE_LIVE", pin["sha256"], pin["identity"])

    def read_checkpoint(self, monitor, row, temperature):
        tag = row["tag"]
        rth = self.work / f"check{tag}.rth"
        rth_pin = monitor.publish(rth, "CHECKPOINT_RTH")
        db_pin = monitor.publish(self.work / f"check{tag}.db", "CHECKPOINT_DB")
        native, independent = read_protected_result(
            monitor, rth, rth_pin, tag=tag, nodes=self.case.mesh.node_count,
            elements=len(self.case.conn) + row["face_count"], native_time=float(self.case.dt),
            deadline=self.deadline,
        )
        need(np.array_equal(native.view("<u8"), temperature.view("<u8")),
             "Native RTH and APDL temperature export differ")
        active_nodes = np.unique(self.case.conn[self.current])
        independent.update(
            APDL_temperature_matches_native_node_by_node=True, physical_step=self.step,
            physical_time_s=row["right_s"], nodes_matching=len(native), active_nodes=len(active_nodes),
            active_elements=int(self.current.sum()), live_source=self.pre_receipt,
        )
        return {"rth": rth_pin, "db": db_pin, "readback": independent}

    def accept_post(self, monitor, path, data, pin, row):
        start = time.monotonic()
        tag = row["tag"]
        temperature = vector(data, self.case.mesh.node_count)
        need(self.pre_receipt is not None, "POST has no independently verified PRE activity")
        need(row["right_s"] == float(self.step * self.case.dt), "The signed global physical clock changed")
        checkpoint = self.read_checkpoint(monitor, row, temperature) if checkpoint_required(row, self.case.steps) else None
        read_done = time.monotonic()
        thermal = self.source_and_energy(row, temperature)
        monitor.publish(path, "NATIVE_POST_TEMPERATURE", pin["sha256"], pin["identity"])
        field = self.work / f"field{tag}.npz"
        with field.open("xb") as stream:
            np.savez_compressed(stream, temperature_K=temperature, seed_K=self.seed, active=self.current,
                                physical_time_s=row["right_s"], interval_left_s=row["left_s"],
                                source_sample_time_s=thermal["source_sample_s"])
        index = monitor.publish(field, "PUBLISHED_SCIENTIFIC_EVIDENCE")
        ledger = self.work / f"dual{tag}.json"
        write_json(ledger, {**thermal, "checkpoint": checkpoint, "field_sha256": index["sha256"]})
        monitor.publish(ledger, "PUBLISHED_SCIENTIFIC_EVIDENCE")
        self.receipts.append(thermal)
        scientific_done = time.monotonic()
        need(thermal["physical_enthalpy_pass"], f"Frozen cumulative centroid enthalpy gate failed at step {tag}")
        self.previous, self.before = temperature, self.current
        if self.step < self.case.steps:
            self.step += 1
            try:
                self.publish_seed(monitor)
            finally:
                self.step -= 1
        return {"step": self.step, "pre_ack_to_post_export_s": start - self.pre_ack_ready,
                "result_read_and_verification_s": read_done - start,
                "science_and_publication_s": scientific_done - read_done,
                "next_seed_prepare_s": time.monotonic() - scientific_done,
                "DPF_checkpoint": checkpoint is not None}

    def poll(self, monitor):
        from atomic_ack import publish_ack

        monitor.check()
        if self.step == self.case.steps + 1:
            return True
        row = self.rows[self.step - 1]
        tag, phase = row["tag"], self.phase
        now = time.monotonic()
        if self.deadline is None:
            self.deadline = now + self.case.resources["gate_seconds"]
        if now > self.deadline:
            raise TimeoutError(f"Native step stalled before {phase} {tag}")
        marker = self.work / f"{phase.lower()}{tag}.flag"
        if not marker.exists():
            return False
        marker_bytes, proof = read_closed(marker, self.work, publication=f"{phase}_READY_{tag}")
        old = self.marker_identities.setdefault(marker, proof["identity"])
        need(old == proof["identity"], "Published stage marker was replaced")
        if marker_bytes is None:
            return False
        peer = self.work / (f"live{tag}.txt" if phase == "PRE" else f"t{tag}.txt")
        data, pin = read_closed(peer, self.work)
        if phase == "PRE":
            self.accept_pre(monitor, peer, data, pin)
        else:
            timing = self.accept_post(monitor, peer, data, pin, row)
        monitor.publish(marker, f"NATIVE_{phase}_MARKER", proof["sha256"], proof["identity"])
        # Drain the growing native streams before either permission is published.
        while not self.logs.live(monitor, force=True):
            if time.monotonic() > self.deadline:
                raise TimeoutError(f"Raw diagnostic backlog before {phase} {tag}")
            monitor.check()
        if time.monotonic() > self.deadline:
            raise TimeoutError(f"{phase} proof completed after its deadline at {tag}")
        monitor.check()
        publish_ack(self.work, self.step, phase, monitor, case_limit=self.limit)
        self.deadline = None
        if phase == "PRE":
            self.pre_ack_ready = time.monotonic()
            self.phase = "POST"
        else:
            timing["post_ack_and_diagnostics_s"] = time.monotonic() - now - sum(
                timing[k] for k in ("result_read_and_verification_s", "science_and_publication_s", "next_seed_prepare_s"))
            if self.step <= 5:
                state = self.logs.progress()
                recent = max(state["raw_peak_observed_bytes"] - self.times[-1]["early_runtime_observation"]
                             ["raw_peak_observed_bytes"], 0) if self.times else state["raw_peak_observed_bytes"]
                projected = state["raw_peak_observed_bytes"] + recent * (self.case.steps - self.step)
                timing["early_runtime_observation"] = {**state, "resources": monitor.latest,
                    "raw_growth_since_previous_POST_bytes": recent,
                    "linear_raw_growth_projection_bytes_diagnostic_only": projected}
                monitor.lifecycle_event("BPR_EARLY_POST_CHECK", **timing)
            self.times.append(timing)
            self.step += 1
            self.phase = "PRE"
            self.pre_receipt = None
        return self.step == self.case.steps + 1
