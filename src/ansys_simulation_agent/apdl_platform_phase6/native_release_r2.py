"""Publish the Phase 6 worker bootstrap correction without changing the model."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

from ansys_simulation_agent.apdl_platform.paths import PROJECT, project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.evidence import read_json, write_json

from . import native_release as original


NAME = "apdl_phase6_multitrack_hgen_91_20261203_r2"
SCOPE = "APDL_PHASE6_MULTITRACK_HGEN_91_20261203_R2_SINGLE_RUN"
VERSION = "APDL_PHASE6_MULTITRACK_HGEN_91_20261203_R2"
ORIGINAL_RELEASE_SHA256 = "RETIRED_NOT_A_PUBLIC_INPUT"
ORIGINAL_ENTRY_SHA256 = "RETIRED_NOT_A_PUBLIC_INPUT"


def original_release():
    root = smp.CANDIDATES / original.NAME
    verified_sha(root / "OFFLINE_RELEASE.json", ORIGINAL_RELEASE_SHA256)
    verified_sha(root / "batch_entry.py", ORIGINAL_ENTRY_SHA256)
    return root, original.verify(root)


def bootstrap_scripts(baseline):
    entry = original.substitute((baseline / "batch_entry.py").read_text("ascii"), (
        ("apdl_platform_phase6.native_release import entry", "apdl_platform_phase6.native_release_r2 import entry"),
    ), "R1 entry")
    worker = original.substitute((baseline / original.WORKER).read_text("utf-8"), (
        ('    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"src"))',
         '    candidate = Path(__file__).resolve().parent\n'
         '    sys.path.insert(0, str(candidate.parents[2] / "src"))'),
    ), "R1 isolated worker")
    compile(entry, "batch_entry.py", "exec")
    compile(worker, original.WORKER, "exec")
    return {"batch_entry.py": entry.encode("ascii"), original.WORKER: worker.encode("utf-8")}


def manifest(root, previous, release, scripts):
    pins = {}
    for path, digest in release["files"].items():
        path = Path(path)
        if path.is_relative_to(previous):
            local = path.relative_to(previous)
            path = root / local
            if local.as_posix() in scripts:
                digest = hashlib.sha256(scripts[local.as_posix()]).hexdigest().upper()
        pins[str(path)] = digest
    module = Path(__file__).resolve()
    module_pin = sha_file(module)
    pins[str(module)] = module_pin
    pins[str(previous / "OFFLINE_RELEASE.json")] = ORIGINAL_RELEASE_SHA256
    code = {**release["code"], module.relative_to(PROJECT).as_posix(): module_pin}
    return {**release, "case_id": NAME, "version": VERSION, "scope": SCOPE, "files": pins, "code": code}


def verify(root):
    require(root == smp.CANDIDATES / NAME, "Unrecognized revised Phase 6 directory")
    previous, release = original_release()
    scripts = bootstrap_scripts(previous)
    expected = manifest(root, previous, release, scripts)
    require(read_json(root / "OFFLINE_RELEASE.json") == expected, "R2 does not match the verified R1 and bootstrap change")
    for path, digest in expected["files"].items():
        verified_sha(Path(path), digest)
    decks = root / "thermal"
    require({file.name for file in decks.iterdir()} == {file.name for file in (previous / "thermal").iterdir()},
            "Revised APDL or step manifest set differs from the original")
    return expected


def build():
    smp.configure()
    root = smp.CANDIDATES / NAME
    require(not root.exists(), "Revised Phase 6 requires a new directory")
    previous, release = original_release()
    scripts = bootstrap_scripts(previous)
    root.mkdir()
    for name in release["files"]:
        src = Path(name)
        if not src.is_relative_to(previous):
            continue
        local = src.relative_to(previous)
        dst = root / local
        dst.parent.mkdir(parents=True, exist_ok=True)
        if local.as_posix() in scripts:
            dst.write_bytes(scripts[local.as_posix()])
        else:
            shutil.copyfile(src, dst)
    write_json(root / "OFFLINE_RELEASE.json", manifest(root, previous, release, scripts))
    write_json(root / "SINGLE_RUN_REQUEST.json", original.request(root, verify(root)))
    return root


def entry(root, options=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--native-coupled", action="store_true")
    parser.add_argument("--approval-file")
    parser.add_argument("--approval-sha256")
    parser.add_argument("--evidence-root")
    args = parser.parse_args(options)
    root = project_path(root)
    smp.configure(root)
    release = verify(root)
    if args.plan:
        result = original.request(root, release)
        require(result == read_json(root / "SINGLE_RUN_REQUEST.json"), "Revised approval request changed")
    else:
        approved = smp.approved_grant(root, release, args.approval_file, args.approval_sha256)
        require(approved.get("process_policy_approval") == release["process_policy"]
                and approved.get("production_closeout_policy") == release["closeout_policy"] and args.evidence_root,
                "An independent approval for this release and its signed policies is required")
        spec = importlib.util.spec_from_file_location("signed_phase6_process", root / original.ENGINE)
        engine = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(engine)
        with smp.launch_lock():
            result = engine.run(root, release, approved, smp.Evidence(project_path(args.evidence_root)))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if args.plan or result["status"] == "NATIVE_PROCESS_VERIFIED" else 2
