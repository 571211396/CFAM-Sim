"""Publish the required reader discriminator without changing structural science."""

import argparse
import importlib.util
import json
from pathlib import Path
import shutil

from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.evidence import read_json, write_json

from . import native_structure as original


NAME = "apdl_phase6_multitrack_structural_history_20261203_r2"
VERSION = NAME.upper()
SCOPE = "APDL_PHASE6_MULTITRACK_STRUCTURAL_HISTORY_20261203_R2_SINGLE_RUN"
ORIGINAL_ENTRY_SHA256 = "RETIRED_NOT_A_PUBLIC_INPUT"
ORIGINAL_RELEASE_SHA256 = "RETIRED_NOT_A_PUBLIC_INPUT"
PLAN = "STRUCTURAL_PROBE_PLAN.json"
COMPARISON = "PHASE6_JOINT_STATE_HISTORY"
ENTRY = original.ENTRY.replace("native_structure import entry", "native_structure_r2 import entry")


def previous_candidate():
    root = smp.CANDIDATES / original.NAME
    verified_sha(root / "batch_entry.py", ORIGINAL_ENTRY_SHA256)
    verified_sha(root / "OFFLINE_RELEASE.json", ORIGINAL_RELEASE_SHA256)
    return root, original.verify(root)


def stage_plan(previous, count):
    stored = read_json(previous / PLAN)
    require(len(stored["stages"]) == count and all("comparison" not in row for row in stored["stages"]),
            "The original stage reader plan does not have the documented missing discriminator")
    return {**stored, "stages": [{**row, "comparison": COMPARISON} for row in stored["stages"]]}


def failure_evidence():
    root = smp.RUNS / (original.NAME + "_native")
    index = root / "NATIVE_EVIDENCE_SHA256_INDEX.json"
    pins = read_json(index)["files"]
    receipt_path = root / "BATCH_NATIVE_RECEIPT.json"
    receipt = read_json(receipt_path)
    require(receipt["claim"]["binding"]["release_sha256"] == ORIGINAL_RELEASE_SHA256
            and receipt["status"] == "FAIL_OR_BLOCKED" and receipt["MAPDL_launches"] == 1
            and receipt["SOLVE_calls"] == 1 and receipt["actual_POST_ACK"] == receipt["stages_POST_committed"] == [],
            "The documented original R1 stop does not match the real native receipt")
    work = Path(receipt["work"])
    worker = work / "dpf_resident.raw"
    files = (receipt_path, root / "JOB_EXIT_AFTER_STOP.json", worker, work / "hs001.txt", work / "hist001.db",
             work / "hist001.rst")
    for path in files:
        verified_sha(path, pins[str(path)])
    require(b"KeyError: 'comparison'" in worker.read_bytes(), "The original worker did not record this field error")
    return {str(index): sha_file(index), **{str(path): pins[str(path)] for path in files}}


def manifest(root, previous, release):
    pins = {}
    for path, value in release["files"].items():
        path = Path(path)
        if path.is_relative_to(previous):
            local = path.relative_to(previous)
            path = root / local
            if local.as_posix() in {"batch_entry.py", PLAN}:
                value = sha_file(path)
        pins[str(path)] = value
    pins[str(previous / "OFFLINE_RELEASE.json")] = ORIGINAL_RELEASE_SHA256
    module = Path(__file__).resolve()
    pins[str(module)] = sha_file(module)
    pins.update(failure_evidence())
    return {**release, "case_id": NAME, "version": VERSION, "scope": SCOPE, "files": pins}


def verify(root):
    require(root == smp.CANDIDATES / NAME, "Unrecognized revised structural release directory")
    previous, release = previous_candidate()
    require((root / "batch_entry.py").read_bytes() == ENTRY.encode("ascii") and
            read_json(root / PLAN) == stage_plan(previous, release["expected_solves"]),
            "R2 differs from the documented metadata-only correction")
    expected = manifest(root, previous, release)
    require(read_json(root / "OFFLINE_RELEASE.json") == expected, "Unexpected structural release differences")
    for path, pin in expected["files"].items():
        verified_sha(path, pin)
    require({p.name for p in (root / "structural").iterdir()} ==
            {p.name for p in (previous / "structural").iterdir()}, "A signed native deck was added or removed")
    return expected


def request(root, release):
    return original.request(root, release) | {"previous_release_sha256": ORIGINAL_RELEASE_SHA256,
             "correction": "STRUCTURAL_PROBE_PLAN.json stages[*].comparison only",
             "science_inputs_unchanged": True}


def build():
    smp.configure()
    previous, release = previous_candidate()
    root = smp.CANDIDATES / NAME
    require(not root.exists(), "The structural metadata correction needs a new directory")
    failure_evidence()
    root.mkdir()
    for name in release["files"]:
        source = Path(name)
        if not source.is_relative_to(previous):
            continue
        local = source.relative_to(previous)
        target = root / local
        target.parent.mkdir(exist_ok=True, parents=True)
        if local.as_posix() == "batch_entry.py":
            target.write_bytes(ENTRY.encode("ascii"))
        elif local.as_posix() == PLAN:
            write_json(target, stage_plan(previous, release["expected_solves"]))
        else:
            shutil.copyfile(source, target)
    write_json(root / "OFFLINE_RELEASE.json", manifest(root, previous, release))
    write_json(root / "SINGLE_RUN_REQUEST.json", request(root, verify(root)))
    return root


def entry(root, options=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--native-structure", action="store_true")
    parser.add_argument("--approval-file")
    parser.add_argument("--approval-sha256")
    parser.add_argument("--evidence-root")
    args = parser.parse_args(options)
    root = project_path(root)
    smp.configure(root)
    release = verify(root)
    if args.plan:
        result = request(root, release)
        require(result == read_json(root / "SINGLE_RUN_REQUEST.json"), "Revised approval request differs from its release")
    else:
        grant = smp.approved_grant(root, release, args.approval_file, args.approval_sha256)
        require(grant.get("production_closeout_policy") == release["closeout_policy"]["name"]
                and grant.get("source_acceptance_policy") == original.SOURCE
                and grant.get("coordinate_policy_approval") == release["coordinate_policy"] and args.evidence_root,
                "The corrected structural release requires a separate exact approval")
        spec = importlib.util.spec_from_file_location("signed_phase6_structure_engine", root / original.ENGINE)
        engine = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(engine)
        with smp.launch_lock():
            result = engine.run(root, release, grant, smp.Evidence(project_path(args.evidence_root)))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if args.plan or result["status"] == "NATIVE_STRUCTURE_AND_CLOSEOUT_VERIFIED" else 2
