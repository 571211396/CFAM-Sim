"""Minimal signed successor for the structural coordinate-roundtrip correction."""

import argparse
import importlib.util
import json
from pathlib import Path
import shutil

from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, verified_sha
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.evidence import read_json
from . import native_suite, structural_dpf
from .coordinate_identity import POLICY


WORKER = "signed_coordinate_dpf.py"
ENGINE = "signed_coordinate_engine.py"


def edit(source, replacements, filename):
    for old, new in replacements:
        require(source.count(old) == 1, "Original signed source no longer has the expected shape")
        source = source.replace(old, new, 1)
    compile(source, filename, "exec")
    return source.encode("utf-8")


def worker_bytes(original_pin):
    path = Path(structural_dpf.__file__).resolve()
    verified_sha(path, original_pin)
    return edit(path.read_text("utf-8"), (
        ('str(Path(__file__).resolve().parents[2])', 'str(Path(__file__).resolve().parents[3] / "src")'),
        ('    readback = reader.read_history_result(dpf, server, rst, mesh_for_apdl(mesh), stage, fields)',
         '    from ansys_simulation_agent.apdl_platform_phase5_followup.coordinate_identity import read_history_result\n'
         '    readback = read_history_result(reader, dpf, server, rst, mesh, stage, fields)'),
    ), WORKER)


def engine_bytes(base):
    return edit(base.decode("utf-8"), (
        ('    live_preflight, prepare_worker, reader_binding,',
         '    live_preflight, reader_binding,'),
        ('from ansys_simulation_agent.apdl_platform_production.production_closeout import',
         'from ansys_simulation_agent.apdl_platform_phase5_followup.coordinate_release import prepare_worker\n'
         'from ansys_simulation_agent.apdl_platform_production.production_closeout import'),
    ), ENGINE)


def prepare_worker(root, monitor, release, stack, evidence):
    # Both successor cases have exactly these two inputs. Restoration retains
    # its separate bit-exact coordinate policy and continuous reference files.
    bindings = {}
    for role, name in (("plan", "STRUCTURAL_PROBE_PLAN.json"), ("reference", "REFERENCE.npz")):
        source, target = root/name, monitor.work/name
        with source.open("rb") as reader, target.open("xb") as writer:
            shutil.copyfileobj(reader, writer)
        pin = monitor.publish(target, "SIGNED_STRUCTURAL_READER_INPUT", release["files"][str(source)])
        bindings[role] = native_suite.reader_binding(target, pin)
    reader = stack.enter_context(structural_dpf.StructuralReader(monitor, release["expected_solves"]))
    reader.worker = root/WORKER
    evidence.write_json("DPF_STRUCTURAL_READY.json", {**reader.start(), "coordinate_policy": POLICY})
    return reader, bindings


def request(root, release):
    return native_suite.request(root, release) | {
        "coordinate_policy":release["coordinate_policy"], "scientific_inputs_preserved": True,
        "original_release_sha256":release["original_release_sha256"],
    }


def verify(root):
    release = native_suite.verify(root)
    require(release["case"] in {"spatial", "process"} and release["coordinate_policy"] == POLICY
            and release["execution_engine"] == ENGINE, "Unknown structural coordinate correction")
    pins = release["files"]
    original = smp.CANDIDATES/release["original_candidate"]
    verified_sha(original/"OFFLINE_RELEASE.json", release["original_release_sha256"])
    original_pins = read_json(original/"OFFLINE_RELEASE.json")["files"]
    files = [*sorted((root/"structural").glob("*.inp")), root/"REFERENCE.npz",
             root/"STRUCTURAL_PROBE_PLAN.json", root/"config/ack_case.toml", root/"atomic_ack.py"]
    for path in files:
        require(pins[str(path)] == original_pins[str(original/path.relative_to(root))],
                "The coordinate correction alters a scientific or handshake input")
    require((root/WORKER).read_bytes() == worker_bytes(pins[str(Path(structural_dpf.__file__).resolve())])
            and (root/ENGINE).read_bytes() == engine_bytes((root/native_suite.ENGINE).read_bytes()),
            "The released engine or DPF replacement differs from its reviewed substitutions")
    return release


def entry(root):
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--native-structure", action="store_true")
    cli.add_argument("--approval-file")
    cli.add_argument("--approval-sha256")
    cli.add_argument("--evidence-root")
    args = cli.parse_args()
    root = project_path(root)
    smp.configure(root)
    release = verify(root)
    if args.plan:
        report = request(root, release)
        require(report == read_json(root/"SINGLE_RUN_REQUEST.json"), "Approval request differs from the release")
    else:
        grant = smp.approved_grant(root, release, args.approval_file, args.approval_sha256)
        require(grant.get("production_closeout_policy") == release["closeout_policy"]["name"]
                and grant.get("source_acceptance_policy") == release["source_acceptance_policy"]
                and grant.get("coordinate_policy_approval") == POLICY and args.evidence_root,
                "Formal approval must bind the closeout, source and coordinate policies")
        spec = importlib.util.spec_from_file_location("signed_coordinate_structure_engine", root/ENGINE)
        engine = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(engine)
        with smp.launch_lock():
            report = engine.run(root, release, grant, smp.Evidence(project_path(args.evidence_root)))
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return 0 if args.plan or report["status"] == "NATIVE_STRUCTURE_AND_CLOSEOUT_VERIFIED" else 2
