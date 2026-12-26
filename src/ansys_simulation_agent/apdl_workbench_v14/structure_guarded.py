"""Publish the unchanged free-edge science with isolated resource supervision."""

import argparse
from hashlib import sha256
import importlib.util
from pathlib import Path
import shutil
import sys

import psutil

from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase5_followup import coordinate_release
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_workbench import project

from . import (native_data, release, resource_sampler, structure, structure_bulk_reader, structure_capacity,
               structure_live, structure_resource_monitor)


PREFIX = structure.PREFIX + "guarded_"
ENTRY = structure.ENTRY.replace("apdl_workbench_v14.structure import entry",
                                "apdl_workbench_v14.structure_guarded import entry")
ENGINE = structure_live.ENGINE
WORKER = structure_capacity.WORKER
EDITED = {Path(ENGINE), Path(WORKER), Path("batch_entry.py")}
REVISED_FIELDS = {"files", "runtime_inputs", "case_id", "scope", "version", "monitor_revision"}
REGRESSION = smp.PROJECT / "workbench/v14/validation/structure_resource_regression.py"


def engine_bytes(source):
    return coordinate_release.edit(source.decode("utf-8"), (
        ("from ansys_simulation_agent.apdl_platform_phase2.native import TimedMonitor",
         "from ansys_simulation_agent.apdl_workbench_v14.structure_resource_monitor import StructureResourceMonitor"),
        ("monitor = TimedMonitor(", "monitor = StructureResourceMonitor("),
    ), ENGINE)


def worker_bytes(source):
    return coordinate_release.edit(source.decode("utf-8"), (
        ("from ansys_simulation_agent.apdl_workbench_v14.structure_reader import check_checkpoint",
         "from ansys_simulation_agent.apdl_workbench_v14.structure_bulk_reader import check_checkpoint"),
    ), WORKER)


def qualifications(parent, base, evidence, proof):
    from .registry import origin

    _, folder, digest = origin(parent, evidence=evidence)
    index = project.load_json(folder / "NATIVE_EVIDENCE_SHA256_INDEX.json")
    receipt_file = folder / "BATCH_NATIVE_RECEIPT.json"
    receipt_sha = verified_sha(receipt_file, index["files"][str(receipt_file)])
    receipt = project.load_json(receipt_file)
    stop_file = folder / "JOB_EXIT_AFTER_STOP.json"
    verified_sha(stop_file, index["files"][str(stop_file)])
    stop = project.load_json(stop_file)
    require(receipt["MAPDL_launches"] == receipt["SOLVE_calls"] == 1 and receipt["actual_POST_ACK"] == []
            and receipt["status"] == "FAIL_OR_BLOCKED" and receipt["science"] == "INCOMPLETE"
            and "resource monitor is stale or unavailable" in receipt["failures"]["runtime"]["error"]
            and stop["controlled_termination"] and stop["job_drained_and_retained_processes_signalled"]
            and stop["kernel_active_count"] == 0 and receipt["licenses"]["after"]["in_use"] == 0,
            "The previous signed structural stop or cleanup is not proved")
    report = project.load_json(proof)
    require(report["status"] == "QUALIFIED_OFFLINE_WITH_NO_MAPDL" and report["runs_mapdl"] == 0
            and report["parent_release_sha256"] == sha_file(parent / "OFFLINE_RELEASE.json")
            and report["prior_evidence_index_sha256"] == digest and report["prior_receipt_sha256"] == receipt_sha
            and report["policy"] == resource_sampler.POLICY and report["resource_freshness_s"] == 8
            and report["dpf_read_limit_s"] == 20 and report["historical_stop_exact_cause"] == "NOT_PROVEN",
            "Offline resource qualification does not bind this run and policy")
    required = {"rss_limit", "work_data_limit", "filesystem_stall", "sampler_exit", "dpf_read_timeout"}
    require(required == set(report["faults"]) and all(entry["post_denied"] and entry["job_drained"]
            for entry in report["faults"].values()), "A signed fault guard was not exercised")
    pressure = report["pressure_trials"]
    require(len(pressure) >= 3 and all(trial["actual_rst_matches_original"] and trial["sample_max_gap_s"] < 8
            and trial["read_s"] + report["max_event_projection_extra_s"] + 3 < 20
            and trial["sampler_closeout_pass"] and len(trial["simulated_events"]) == base["expected_solves"]
            for trial in pressure), "The repeated full-size engineering load or DPF time margin did not qualify")
    modules = (resource_sampler, structure_resource_monitor, structure_bulk_reader)
    code = {str(Path(module.__file__).resolve()): sha_file(module.__file__) for module in modules}
    require(report["validated_code"] == code and report["modified_worker_sha256"] ==
            sha256(worker_bytes((parent / WORKER).read_bytes())).hexdigest().upper(), "Validated sampler or reader code changed")
    verified_sha(REGRESSION, report["regression_script_sha256"])
    return {"policy": resource_sampler.POLICY, "parent_candidate": str(parent),
            "parent_release_sha256": report["parent_release_sha256"], "prior_receipt_sha256": receipt_sha,
            "prior_index_sha256": digest, "qualification": str(proof), "qualification_sha256": sha_file(proof),
            "sampler_commit_bytes": structure_resource_monitor.SAMPLER_COMMIT_BYTES,
            "resource_freshness_s": 8, "per_job_query_seconds": 2, "dpf_read_limit_s": 20,
            "directory_chunk_entries": resource_sampler.CHUNK,
            "directory_entry_limit_per_root": resource_sampler.MAX_ENTRIES,
            "exact_historical_cause": "NOT_PROVEN"}


def request(root, meta):
    return structure_capacity.request(root, meta) | {"monitor_revision": meta["monitor_revision"]}


def publish(candidate, evidence, qualification):
    parent, evidence, proof = map(project_path, (candidate, evidence, qualification))
    base = structure_capacity.verify(parent)
    revision = qualifications(parent, base, evidence, proof)
    pins = dict(base["runtime_inputs"])
    for path in (parent / "OFFLINE_RELEASE.json", proof, REGRESSION, evidence / "BATCH_NATIVE_RECEIPT.json",
                 evidence / "JOB_EXIT_AFTER_STOP.json", evidence / "NATIVE_EVIDENCE_SHA256_INDEX.json",
                 Path(__file__), Path(resource_sampler.__file__), Path(structure_resource_monitor.__file__),
                 Path(structure_bulk_reader.__file__), Path(sys._base_executable), Path(psutil.__file__),
                 Path(psutil._psplatform.__file__), Path(psutil._psplatform.cext.__file__)):
        pins[str(path.resolve())] = sha_file(path)
    stamp = project.identity({"revision": revision, "publisher": sha_file(__file__)})[:12].lower()
    root = smp.CANDIDATES / (PREFIX + stamp)
    if not root.exists():
        changes = {Path(ENGINE): engine_bytes((parent / ENGINE).read_bytes()),
                   Path(WORKER): worker_bytes((parent / WORKER).read_bytes()),
                   Path("batch_entry.py"): ENTRY.encode("ascii")}
        with release.staging("structure_guarded") as stage:
            for rel in structure_capacity.local_files(parent, base):
                path = stage / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                if rel in changes:
                    path.write_bytes(changes[rel])
                else:
                    shutil.copyfile(parent / rel, path)
            meta = base | release.identity(root.name, structure.STATUS, structure.POLICY) | {
                "runtime_inputs": pins, "monitor_revision": revision}
            release.commit(stage, root, meta, pins, request=request)
    verify(root)
    return root


def verify(candidate):
    root = project_path(candidate)
    meta = release.verify_inventory(root)
    revision = meta["monitor_revision"]
    parent = project_path(revision["parent_candidate"])
    path = parent / "OFFLINE_RELEASE.json"
    verified_sha(path, revision["parent_release_sha256"])
    base = project.load_json(path)
    require(root.name.startswith(PREFIX) and parent.name.startswith(structure_capacity.PREFIX)
            and revision["policy"] == resource_sampler.POLICY and meta["resources"] == structure_capacity.CAPS
            and meta["expected_solves"] == 5 and meta["status"] == structure.STATUS
            and str(Path(sys.executable).resolve()) == meta["python"]
            and str(Path(sys._base_executable).resolve()) in meta["runtime_inputs"]
            and str(Path(psutil._psplatform.cext.__file__).resolve()) in meta["runtime_inputs"]
            and meta["runtime_inputs"] == {path: pin for path, pin in meta["files"].items()
                                          if not Path(path).is_relative_to(root)}
            and all(meta["runtime_inputs"].get(path) == pin for path, pin in base["runtime_inputs"].items())
            and {k: v for k, v in meta.items() if k not in REVISED_FIELDS} ==
                {k: v for k, v in base.items() if k not in REVISED_FIELDS},
            "Independent resource supervision altered the frozen science or limits")
    before = structure_capacity.local_files(parent, base)
    after = structure_capacity.local_files(root, meta)
    require(before.keys() == after.keys() and all(after[rel] == pin for rel, pin in before.items() if rel not in EDITED),
            "Structural APDL, reference or physical event identity changed")
    for name, transform in ((ENGINE, engine_bytes), (WORKER, worker_bytes)):
        verified_sha(parent / name, before[Path(name)])
        require((root / name).read_bytes() == transform((parent / name).read_bytes()), "Unexpected signed runtime edits")
    require((root / "batch_entry.py").read_bytes() == ENTRY.encode("ascii")
            and project.load_json(root / "SINGLE_RUN_REQUEST.json") == request(root, meta) | {"candidate": str(root)},
            "Entry or standalone approval does not bind the resource revision")
    return meta


def entry(path, options=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--native-structure", action="store_true")
    parser.add_argument("--approval-file")
    parser.add_argument("--approval-sha256")
    parser.add_argument("--evidence-root")
    args = parser.parse_args(options)
    root = project_path(path)
    meta = verify(root)
    if args.plan:
        print(project.encoded(project.load_json(root / "SINGLE_RUN_REQUEST.json")).decode("utf-8"), end="")
        return 0
    smp.configure(root)
    grant = smp.approved_grant(root, meta, args.approval_file, args.approval_sha256)
    require(grant.get("production_closeout_policy") == meta["closeout_policy"]["name"]
            and grant.get("source_acceptance_policy") == structure.POLICY
            and grant.get("coordinate_policy_approval") == coordinate_release.POLICY and args.evidence_root,
            "The isolated monitor release requires its own signed single-start approval")
    spec = importlib.util.spec_from_file_location("signed_wb14_guarded_structure", root / ENGINE)
    controller = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(controller)
    with smp.launch_lock():
        report = controller.run(root, meta, grant, smp.Evidence(project_path(args.evidence_root)))
    print(project.encoded(report).decode("utf-8"), end="")
    return 0 if report["status"] == "NATIVE_STRUCTURE_AND_CLOSEOUT_VERIFIED" else 2


class Dataset(structure.Dataset):
    def __init__(self, candidate, evidence, index):
        self.release = verify(candidate)
        (self.candidate, self.evidence, self.identity, self.release_sha,
         self.pins, self.receipt, self.work) = native_data.authenticated_run(candidate, evidence, index, structural=True)
        self.key = self.release["case_id"]
        self.mesh, self.rows, self.reference = structure.decode_inputs(self.candidate)
        self.count, self.pin = len(self.rows), self.identity
        expected = list(range(1, self.count + 1))
        require(self.receipt["actual_POST_ACK"] == self.receipt["stages_POST_committed"] == expected
                and self.receipt["SOLVE_calls"] == self.count, "Structural results lack formal POST commits")
        self.metadata = {"frames": self.count, "science": self.receipt["science"],
                         "engineering": self.receipt["status"], "source_sha256": self.identity}
