"""Prepare a one-start structural revision after a measured Job RSS hard stop."""

import argparse
import importlib.util
from pathlib import Path
import shutil
import sys

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase5_followup import coordinate_release
from ansys_simulation_agent.apdl_platform_phase6 import native_structure
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_workbench import project

from . import native_data, release, structure, structure_live, structure_reader


PREFIX = structure.PREFIX + "capacity_"
POLICY = "WB14_STRUCTURAL_RSS_REBASE_SINGLE_PASS_DPF_V1"
ENTRY = structure.ENTRY.replace("apdl_workbench_v14.structure import entry",
                                "apdl_workbench_v14.structure_capacity import entry")
WORKER = coordinate_release.WORKER
CAPS = native_structure.CAPS | {
    "owned_rss_bytes": 6 << 30,
    "working_bytes": 10 << 30,
    "log_review_bytes": 1 << 30,
    "startup_ram_bytes": 16 << 30,
    "startup_disk_bytes": 20 << 30,
    "gate_seconds": 120,
}
REVISED_FIELDS = {"files", "runtime_inputs", "case_id", "scope", "version", "resources",
                  "conditional_working_estimate_bytes", "resource_revision"}


def single_pass_worker(source):
    code = source.decode("utf-8")
    start = code.index("\ndef check_checkpoint(") + 1
    end = code.index("\ndef serve(", start)
    worker = (code[:start] +
              "from ansys_simulation_agent.apdl_workbench_v14.structure_reader import check_checkpoint\n\n" +
              code[end:])
    compile(worker, WORKER, "exec")
    return worker.encode("utf-8")


def local_files(root, meta):
    return {Path(path).relative_to(root): pin for path, pin in meta["files"].items()
            if Path(path).is_relative_to(root)}


def request(root, meta):
    return structure_live.request(root, meta) | {"resource_revision": meta["resource_revision"]}


def measured_budget(parent, base, evidence, index_sha, original_path, single_pass_path):
    _, _, _, parent_sha, pins, receipt, work = native_data.authenticated_run(parent, evidence, index_sha)
    require(receipt["status"] == "FAIL_OR_BLOCKED" and receipt["science"] == "INCOMPLETE"
            and receipt["SOLVE_calls"] == 1 and receipt["actual_POST_ACK"] == []
            and receipt["monitor_fault"] == "RuntimeError: The aggregate Job RSS limit was exceeded",
            "A first-structure RSS hard stop with zero POST is required")
    exit_path = evidence / "JOB_EXIT_AFTER_STOP.json"
    exits = project.load_json(verified_path(exit_path, pins[str(exit_path)]))
    peak_rss = exits["peak_observed_job_rss_bytes"]
    require(exits["controlled_termination"] and exits["job_drained_and_retained_processes_signalled"]
            and exits["kernel_active_count"] == 0 and receipt["licenses"]["after"]["in_use"] == receipt["licenses"]["before"]["in_use"]
            and base["resources"]["owned_rss_bytes"] < peak_rss < CAPS["owned_rss_bytes"],
            "The stop, process shutdown or retained memory evidence did not reconcile")

    originals = project.load_json(original_path)
    revised = project.load_json(single_pass_path)
    changed = (originals, revised)
    receipt_path = evidence / "BATCH_NATIVE_RECEIPT.json"
    for replay in changed:
        require(replay["MAPDL_launches_this_audit"] == 0 and replay["step"] == 1
                and replay["original_receipt_sha256"] == pins[str(receipt_path)]
                and replay["original_evidence_sha256"] == index_sha,
                "DPF replay does not bind the stopped native run")
        require(all(pins[str(work / replay["native_source_files"][role]["name"])] ==
                    replay["native_source_files"][role]["sha256"] for role in ("export", "db", "rst")),
                "DPF replay did not use indexed native fields")
    old_peak, new_peak = (item["reader_memory_bytes"]["signed_fields_read"]["peak_wset_bytes"] for item in changed)
    require(originals["reader_variant"] == "original" and revised["reader_variant"] == "single_pass"
            and originals["observed"] == revised["observed"] and new_peak < old_peak,
            "The revised reader must match the first native event through the reference comparisons")
    counts = [sum(row["active"]) for row in project.load_json(parent / structure.PLAN)["stages"]]
    count = base["expected_solves"]
    require(count == len(counts) == 5 and counts[0] == revised["observed"]["header"]["nelm"],
            "Native resource measurement does not match the signed stage sizes")
    first_bytes = receipt["peak_controlled_bytes"]
    log = work / "batch2a.out"
    log_bytes = verified_path(log, pins[str(log)]).stat().st_size
    scale_num, scale_den = count * max(counts), counts[0]
    working_estimate = (first_bytes * scale_num + scale_den - 1) // scale_den
    log_estimate = (log_bytes * scale_num + scale_den - 1) // scale_den
    require(working_estimate < CAPS["working_bytes"] and log_estimate < CAPS["log_review_bytes"],
            "The measured five-event projection exceeds the signed caps")
    return {"policy": POLICY, "parent_candidate": str(parent), "parent_release_sha256": parent_sha,
            "prior_index_sha256": index_sha, "prior_receipt_sha256": pins[str(receipt_path)],
            "first_job_peak_rss_bytes": peak_rss, "first_job_commit_peak_bytes": exits["kernel_job_commit_peak_bytes"],
            "first_peak_controlled_bytes": first_bytes, "first_mapdl_out_bytes": log_bytes,
            "working_projection_bytes": working_estimate, "mapdl_out_projection_bytes": log_estimate,
            "live_element_counts": counts, "reader_peak_working_set_bytes": [old_peak, new_peak],
            "reader_elapsed_s": [item["elapsed_for_signed_read_s"] for item in changed],
            "post_ACKs_in_prior_run": 0, "prior_native_starts_consumed": 1}


def verified_path(path, pin):
    verified_sha(path, pin)
    return path


def publish(candidate, evidence, index_sha, original_replay, single_pass_replay):
    parent, evidence, original_replay, single_pass_replay = map(
        project_path, (candidate, evidence, original_replay, single_pass_replay))
    base = structure_live.verify(parent)
    require(parent.name.startswith(structure_live.PREFIX + "free_edge_") and "free_edge_assessment_policy" in base,
            "Resource revision is scoped to the free-edge study")
    revision = measured_budget(parent, base, evidence, index_sha.upper(), original_replay, single_pass_replay)
    paths = dict(base["runtime_inputs"])
    for path in (parent / "OFFLINE_RELEASE.json", original_replay, single_pass_replay,
                 evidence / "BATCH_NATIVE_RECEIPT.json", evidence / "JOB_EXIT_AFTER_STOP.json",
                 evidence / "NATIVE_EVIDENCE_SHA256_INDEX.json", Path(__file__), Path(structure_reader.__file__)):
        paths[str(path.resolve())] = sha_file(path)
    stamp = project.identity({"resource_revision": revision, "caps": CAPS, "code": paths[str(Path(__file__).resolve())],
                              "reader": paths[str(Path(structure_reader.__file__).resolve())]})[:12].lower()
    root = smp.CANDIDATES / (PREFIX + stamp)
    if not root.exists():
        with release.staging("structure_capacity") as stage:
            for rel in local_files(parent, base):
                target = stage / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                if rel.name == "batch_entry.py":
                    target.write_text(ENTRY, encoding="ascii")
                elif rel.name == WORKER:
                    target.write_bytes(single_pass_worker((parent / rel).read_bytes()))
                else:
                    shutil.copyfile(parent / rel, target)
            identity = release.identity(root.name, structure.STATUS, structure.POLICY)
            meta = base | identity | {"resources": CAPS, "runtime_inputs": paths,
                "resource_revision": revision, "conditional_working_estimate_bytes": revision["working_projection_bytes"]}
            release.commit(stage, root, meta, paths, request=request)
    verify(root)
    return root


def verify(candidate):
    root = project_path(candidate)
    meta = release.verify_inventory(root)
    revision = meta["resource_revision"]
    parent = project_path(revision["parent_candidate"])
    parent_release = parent / "OFFLINE_RELEASE.json"
    base = project.load_json(verified_path(parent_release, revision["parent_release_sha256"]))
    require(root.name.startswith(PREFIX) and parent.name.startswith(structure_live.PREFIX + "free_edge_")
            and revision["policy"] == POLICY and meta["resources"] == CAPS
            and meta["expected_solves"] == 5 and meta["status"] == structure.STATUS
            and meta["runtime_inputs"] == {path: pin for path, pin in meta["files"].items()
                                          if not Path(path).is_relative_to(root)}
            and all(meta["runtime_inputs"].get(path) == pin for path, pin in base["runtime_inputs"].items())
            and {k: v for k, v in meta.items() if k not in REVISED_FIELDS} ==
                {k: v for k, v in base.items() if k not in REVISED_FIELDS},
            "Resource revision altered the original scientific or operational policy")
    original_files, revised_files = local_files(parent, base), local_files(root, meta)
    original_worker = verified_path(parent / WORKER, original_files[Path(WORKER)])
    require(original_files.keys() == revised_files.keys()
            and all(revised_files[rel] == pin for rel, pin in original_files.items()
                    if rel.name not in ("batch_entry.py", WORKER))
            and (root / "batch_entry.py").read_text(encoding="ascii") == ENTRY
            and (root / WORKER).read_bytes() == single_pass_worker(original_worker.read_bytes()),
            "The signed APDL, structural history or controller changed")
    expected = request(root, meta) | {"candidate": str(root)}
    require(project.load_json(root / "SINGLE_RUN_REQUEST.json") == expected, "Approval request does not match the release")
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
            "The resource revision needs its own signed single-start approval")
    spec = importlib.util.spec_from_file_location("signed_wb14_capacity_structure", root / structure_live.ENGINE)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("candidate", "evidence", "index_sha", "original_replay", "single_pass_replay"):
        parser.add_argument(key)
    args = parser.parse_args()
    storage.configure_process_storage()
    root = publish(**vars(args))
    print(root)
    print(project.encoded(project.load_json(root / "SINGLE_RUN_REQUEST.json")["standalone_approval_json"]).decode("utf-8"))


if __name__ == "__main__":
    main()
