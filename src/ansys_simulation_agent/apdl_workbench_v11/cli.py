"""Project, native run, recovery and result commands for Workbench V1.1."""

import argparse
from pathlib import Path
import subprocess
import sys

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file
from ansys_simulation_agent.apdl_workbench import cli as legacy, native, project, results

from . import VERSION, acceptance, continuation, materials, production, recovery, research, result_access, robot, sources, structure


INHERITED = {"new", "copy", "thermal-stage", "fibre-audit"}
ARCHIVES = ("bpr100", "bpr150", "bpr150_fine", "bpr200", "phase6_thermal", "phase6_structure")


def is_structural(candidate):
    return project.load_json(Path(candidate) / "OFFLINE_RELEASE.json")["status"] == structure.STATUS


def run_argv(candidate, grant, digest, evidence, *, project_file=None):
    require(project_file is None or not is_structural(candidate), "A structural candidate already binds its project and heat history")
    if project_file:
        return production.launch_argv(project_file, candidate, grant, digest, evidence)
    if is_structural(candidate):
        return structure.argv(candidate, grant, digest, evidence)
    if project.load_json(Path(candidate)/"OFFLINE_RELEASE.json")["status"] == continuation.STATUS:
        return continuation.argv(candidate, grant, digest, evidence)
    return native.run_signed(candidate, grant, digest, evidence)


def project_action(action, path, *, output=None, build_dir=None):
    backend = production.route_builder(path)
    if backend != "SMALL_REFERENCE":
        require(action != "publish", "Use the independently signed production window linked in the verified plan")
        target = Path(output) / "PRODUCTION_PLAN.json" if output and action == "build" else output
        return production.plan(path, target)
    doc = project.read_project(path)
    if "laser_system" in doc:
        require(action != "publish", "Multi-source coupled inputs have offline evidence. A separately validated native source release is required")
        if action == "build":
            return sources.build(path, output)
        model = sources.compile_project(path)
        if output:
            project.write_exclusive(project.output_directory(output), model.inputs())
        return native.summary(model) | {"backend": backend, "readiness": "OFFLINE_MULTISOURCE"}
    argv = [action, str(path)]
    if output:
        argv.extend(("--output", str(output)))
    if build_dir:
        argv.extend(("--build-dir", str(build_dir)))
    return legacy.main(argv)


def view(args):
    dataset = (result_access.Frames(results.open_dataset(args.demo)) if args.demo else
               result_access.open_native(args.candidate, args.evidence_root, args.index_sha256))
    try:
        frame = dataset.frame((args.frame if args.frame is not None else dataset.count) - 1)
        field = args.field or next(iter(frame.fields))
        frame = result_access.field_provenance(frame, field)
        report = {"dataset": dataset.metadata, "frame": frame.event, "time_exact_s": frame.time,
                  "field": field, "extrema": results.extrema(frame, field, args.material)}
        if args.probe_mm:
            report["probe"] = results.probe(frame, field, [x / 1000 for x in args.probe_mm], args.material)
        if args.export_directory:
            report["export"] = results.export_bundle(frame, args.export_directory, name=field, material=args.material)
        if args.vtu:
            report["vtu"] = str(results.export_vtu(frame, field, args.vtu, args.material))
        if args.ledger:
            report["ledger"] = str(legacy.write_ledger(dataset, args.ledger))
        return report
    finally:
        dataset.close()


def parser():
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--version", action="version", version=VERSION)
    actions = command.add_subparsers(dest="action")
    actions.add_parser("gui").add_argument("project", nargs="?")
    actions.add_parser("doctor")
    for action in ("validate", "plan", "preview", "build", "publish"):
        sub = actions.add_parser(action)
        sub.add_argument("project")
        if action in {"preview", "build"}:
            sub.add_argument("--output", required=action == "build")
        if action == "publish":
            sub.add_argument("--build-dir")
    actions.add_parser("estimate").add_argument("project")
    sub = actions.add_parser("production-project")
    sub.add_argument("key", choices=ARCHIVES[:4])
    sub.add_argument("output")
    sub.add_argument("--backend", choices=production.BACKENDS[1:], default=production.BACKENDS[1])
    for action in ("run", "resume", "status"):
        sub = actions.add_parser(action)
        sub.add_argument("candidate")
        if action == "run":
            sub.add_argument("--project", help="The production project binding this signed window")
        if action in {"run", "resume"}:
            for flag in ("approval-file", "approval-sha256", "evidence-root"):
                sub.add_argument("--" + flag, required=action == "run")
        else:
            sub.add_argument("--evidence-root")
    for action in ("native-audit", "checkpoint-replay", "structure-plan"):
        sub = actions.add_parser(action)
        sub.add_argument("candidate")
        sub.add_argument("--evidence-root", required=True)
        sub.add_argument("--index-sha256", required=True)
        sub.add_argument("--output", required=True)
        if action == "checkpoint-replay":
            sub.add_argument("--step", type=int, required=True)
        elif action == "structure-plan":
            sub.add_argument("--steps", type=int, nargs="+")
            sub.add_argument("--z-children", type=int, choices=(2, 4, 8), default=4)
    actions.add_parser("structure-publish").add_argument("prepared")
    for action in ("cooling-variant","continuation-publish"):
        sub = actions.add_parser(action)
        sub.add_argument("candidate")
        sub.add_argument("--evidence-root", required=True)
        sub.add_argument("--index-sha256", required=True)
        if action == "cooling-variant":
            sub.add_argument("--extension-s", required=True)
            sub.add_argument("--output", required=True)
        else:
            sub.add_argument("--step", type=int, required=True)
            sub.add_argument("--last", type=int, required=True)
    sub = actions.add_parser("robot")
    sub.add_argument("source")
    sub.add_argument("--profile")
    sub.add_argument("--output", required=True)
    sub = actions.add_parser("scan")
    sub.add_argument("project")
    sub.add_argument("parameters")
    sub.add_argument("--output", required=True)
    sub = actions.add_parser("material-check")
    sub.add_argument("card")
    sub.add_argument("--purpose", choices=("validation", "calibration", "prediction", "exploration"), default="validation")
    sub = actions.add_parser("compare")
    sub.add_argument("archive", choices=ARCHIVES, nargs="+")
    sub.add_argument("--output", required=True)
    sub.add_argument("--probe-mm", nargs=3, type=float)
    sub = actions.add_parser("results")
    select = sub.add_mutually_exclusive_group(required=True)
    select.add_argument("--demo", choices=ARCHIVES)
    select.add_argument("--candidate")
    for flag in ("evidence-root", "index-sha256", "field", "export-directory", "vtu", "ledger"):
        sub.add_argument("--" + flag)
    sub.add_argument("--frame", type=int)
    sub.add_argument("--material", type=int)
    sub.add_argument("--probe-mm", nargs=3, type=float)
    return command


def main(argv=None):
    options = sys.argv[1:] if argv is None else argv
    if options and options[0] in INHERITED:
        return legacy.main(options)
    commands = parser()
    args = commands.parse_args(options)
    storage.configure_process_storage()
    action = args.action
    if action in (None, "gui"):
        from .desktop import launch
        launch(getattr(args, "project", None))
        return 0
    if action == "doctor":
        data = legacy.runtime_info() | {"version": VERSION, "available_backend_classes": production.BACKENDS}
    elif action == "estimate":
        data = (production.scale_envelope(args.project) if production.route_builder(args.project)=="SMALL_REFERENCE"
                else production.plan(args.project))
    elif action in {"validate", "preview", "plan", "build", "publish"}:
        data = project_action(action, args.project, output=getattr(args, "output", None),
                              build_dir=getattr(args, "build_dir", None))
        if isinstance(data, int):
            return data
    elif action == "production-project":
        path = production.make_project(args.key, args.output, backend=args.backend)
        data = {"project": str(path), "sha256": sha_file(path)}
    elif action == "run":
        return subprocess.call(run_argv(args.candidate, args.approval_file, args.approval_sha256,
                                        args.evidence_root, project_file=args.project))
    elif action == "resume":
        provided = [args.approval_file, args.approval_sha256, args.evidence_root]
        require(not any(provided) or all(provided), "Supply the exact grant, its SHA and a fresh evidence directory")
        policy = project.load_json(Path(args.candidate)/"OFFLINE_RELEASE.json").get("process_policy")
        if policy == continuation.POLICY:
            if all(provided):
                return subprocess.call(continuation.argv(args.candidate,*provided))
            data = continuation.request(Path(args.candidate).resolve(),continuation.verify(args.candidate))
        elif policy == native.POLICY:
            require(not any(provided), "This workbench variable-clock release has no signed native continuation")
            data = recovery.status(args.candidate)
        else:
            return legacy.main(options)
    elif action == "status":
        data = recovery.status(args.candidate, args.evidence_root)
    elif action == "structure-plan":
        data = structure.prepare(args.candidate, args.evidence_root, args.index_sha256, args.output,
                                 steps=args.steps, z_children=args.z_children)
    elif action == "structure-publish":
        root = structure.publish(args.prepared)
        data = project.load_json(root / "SINGLE_RUN_REQUEST.json")
    elif action in {"native-audit", "checkpoint-replay", "cooling-variant", "continuation-publish"}:
        source = result_access.NativeThermal(args.candidate, args.evidence_root, args.index_sha256)
        if action == "native-audit":
            data = acceptance.native_audit(source, args.output)
        elif action == "checkpoint-replay":
            data = recovery.offline_replay(source, args.step, args.output)
        elif action == "continuation-publish":
            root = continuation.publish(source,args.step,args.last)
            data = project.load_json(root/"SINGLE_RUN_REQUEST.json")
        else:
            data = structure.variant(source, args.output, args.extension_s)
    elif action == "robot":
        data = robot.export_preview(args.source, args.output, args.profile)
    elif action == "scan":
        data = research.scan(args.project, project.load_json(args.parameters), args.output)
    elif action == "material-check":
        data = materials.inspect(project.load_json(args.card), Path(args.card).resolve().parent, purpose=args.purpose)
    elif action == "compare":
        summaries = []
        for key in args.archive:
            dataset = result_access.Frames(results.open_dataset(key))
            try:
                probe = [coord / 1000 for coord in args.probe_mm] if args.probe_mm else None
                summaries.append(research.summarize_history(dataset, probe_xyz_m=probe))
            finally:
                dataset.close()
        data = {"comparisons": summaries, "native_starts": 0}
        project.write_exclusive(project.output_directory(args.output), data)
    elif action == "results":
        require(not args.candidate or (args.evidence_root and args.index_sha256), "Supply the independent run index SHA-256")
        data = view(args)
    sys.stdout.write(project.encoded(data).decode("utf-8"))
    return 0
