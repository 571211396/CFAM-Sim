"""APDL Research Workbench V1.2 desktop and project commands."""

import argparse
from pathlib import Path
import subprocess
import sys

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file
from ansys_simulation_agent.apdl_workbench import native, project
from ansys_simulation_agent.apdl_workbench_v11 import cli as previous
from ansys_simulation_agent.apdl_workbench_v11 import production as v11_production

from . import VERSION, laser_release, model, production, research, robot


OWN = {"gui", "doctor", "plan", "validate", "estimate", "preview", "build", "publish", "production-compile",
       "robot-inspect", "robot-project", "reference", "scan", "production-compare", "compare-runs", "source-crosscheck",
       "apdl-open", "apdl-export", "apdl-verify"}


def compile_action(action,path,*,backend=None,output=None,build_dir=None):
    path = Path(path).resolve(strict=True)
    raw = project.load_json(path)
    if raw.get("schema") == v11_production.PRODUCTION_SCHEMA:
        require(backend in (None,"AUTO",raw["backend"]), "Use the verified backend bound to the production project")
        if action in ("build","production-compile"):
            target = Path(output)/"PRODUCTION_BUILD.json" if output and action=="build" else output
            return production.compile_project(path,target)
        if action == "publish":
            data = v11_production.plan(path)
            return {"published_windows":data["signed_windows"],"status":"FROZEN_PRODUCTION_REQUESTS_REFERENCE",
                    "fresh_start_requests":0,"native_starts":0}
        return v11_production.plan(path,output)
    require(action != "production-compile", "Select a verified production project")
    doc = project.read_project(path)
    if action == "publish":
        require(not doc.get("geometry_review",{}).get("unresolved") and "device_provenance" not in doc,
                "This device project's evidence supports offline compilation")
        if "laser_system" in doc:
            require(build_dir is None and backend in (None,"AUTO","SMALL_REFERENCE"),
                    "The independently sealed nozzle-source verification rechecks its own small-model decks")
            root = laser_release.publish(path)
            return {"candidate":str(root),"request":project.load_json(root/"SINGLE_RUN_REQUEST.json")}
    compiled = model.compile_document(doc,path.parent,backend)
    original_release_route = (compiled[1] is not None and compiled[2] == "SMALL_REFERENCE"
                              and "laser_system" not in doc and "device_provenance" not in doc)
    if action == "build":
        require(output is not None, "Choose a new build directory")
        if original_release_route:
            return previous.project_action(action,path,output=output)
        return model.build(path,output,backend=backend,compiled=compiled,expected_project=project.identity(doc))
    if action == "publish":
        require(original_release_route, "Only the validated small-model route is eligible for a new native release")
        return previous.project_action(action,path,build_dir=build_dir)
    body = model.plan(doc,compiled)
    if output:
        project.write_exclusive(project.output_directory(output),body)
    return body


def robot_project(source, template, profile, output):
    p = Path(profile).resolve(strict=True)
    data = project.load_json(p)
    report = robot.inspect(source,chord_error_m=data.get("chord_error_m",5e-6))
    converted = robot.convert(report,data)
    doc = project.read_project(template)
    # Start with the reviewed geometry template and preserve the field gate on every subsequent build.
    gate = Path(data["machine_gate"]).resolve(strict=True)
    require(data["classification"] == "OFFLINE_GEOMETRY_SCENARIO" and doc.get("geometry_review",{}).get("unresolved"),
            "An unsigned device import is a geometry scenario until its scientific inputs have been reviewed")
    doc["path"] = {"format":"events_si","events":converted["events"]}
    doc["device_provenance"] = {"source":{"path":report["source"],"sha256":report["sha256"]},
        "profile":{"path":str(p),"sha256":sha_file(p)},"machine_gate":{"path":str(gate),"sha256":sha_file(gate)},
        "classification":data["classification"],"lineage":converted["lineage"],"translation_m":data["translation_m"]}
    target = project.output_directory(output)
    project.write_exclusive(target,doc)
    return {"project":str(target),"project_sha256":sha_file(target),"source":report["source"],"source_sha256":report["sha256"],
            "motion_count":report["motion_count"],"nominal_motion_time_s":report["nominal_motion_time_s"],
            "unbound":report["unbound_motion_or_process"],"native_starts":0}


def parser(*,extra_archives=()):
    command = argparse.ArgumentParser(description=__doc__,epilog="Inherited signed commands: new, copy, production-project, "
        "run, resume, status, thermal-stage, structure-plan, structure-publish, results, material-check, continuation-publish.")
    command.add_argument("--version",action="version",version=VERSION)
    actions = command.add_subparsers(dest="action")
    actions.add_parser("gui").add_argument("project",nargs="?")
    actions.add_parser("doctor")
    for name in ("build","plan","validate","estimate","preview","publish","production-compile","reference"):
        sub = actions.add_parser(name)
        sub.add_argument("project",type=Path)
        sub.add_argument("--backend",choices=model.ROUTES)
        sub.add_argument("--output",type=Path,required=name in ("build","reference"))
        if name == "publish":
            sub.add_argument("--build-dir",type=Path)
        if name == "reference":
            sub.add_argument("--last",type=int)
    inspect = actions.add_parser("robot-inspect")
    inspect.add_argument("source",type=Path)
    inspect.add_argument("--output",type=Path)
    device = actions.add_parser("robot-project")
    for name in ("source","template","profile","output"):
        device.add_argument(name,type=Path)
    scan = actions.add_parser("scan")
    for name in ("project","specs","output"):
        scan.add_argument(name,type=Path)
    compare = actions.add_parser("production-compare")
    compare.add_argument("output",type=Path)
    compare.add_argument("--cases",nargs="+",default=["bpr100","bpr150","bpr200"])
    compare.add_argument("--probe-mm",type=float,nargs=3)
    compare.add_argument("--stride",type=int,default=32)
    compare.add_argument("--no-figure",action="store_true")
    compare_runs = actions.add_parser("compare-runs")
    compare_runs.add_argument("manifest",type=Path)
    compare_runs.add_argument("output",type=Path)
    compare_runs.add_argument("--probe-mm",type=float,nargs=3)
    compare_runs.add_argument("--material",type=int)
    source_check = actions.add_parser("source-crosscheck")
    source_check.add_argument("project",type=Path)
    source_check.add_argument("--output",type=Path)
    for name in ("apdl-open","apdl-export"):
        post = actions.add_parser(name,help="Open or package a committed result for Mechanical APDL")
        origin = post.add_mutually_exclusive_group(required=True)
        origin.add_argument("--archive",choices=(*previous.ARCHIVES,*extra_archives))
        origin.add_argument("--candidate",type=Path)
        post.add_argument("--evidence-root",type=Path)
        post.add_argument("--index-sha256")
        selection = post.add_mutually_exclusive_group()
        selection.add_argument("--frame",type=int,help="One-based frame number")
        selection.add_argument("--event")
        selection.add_argument("--time",help="Exact physical time in seconds, decimal or rational")
        post.add_argument("--field")
        post.add_argument("--material",type=int)
        post.add_argument("--deform",type=float)
        post.add_argument("--limits",nargs=2,type=float,metavar=("MIN","MAX"),help="Colorbar limits in SI")
        post.add_argument("--no-edges",action="store_true")
        if name == "apdl-export":
            post.add_argument("--output",required=True,type=Path)
    actions.add_parser("apdl-verify",help="Compare APDL readback with all archived samples in a bundle").add_argument("directory",type=Path)
    return command


def main(argv=None):
    options = sys.argv[1:] if argv is None else argv
    if len(options)>1 and options[0] in {"run","status"} and laser_release.follows(Path(options[1])):
        args = previous.parser().parse_args(options)
        if args.action=="status":
            print(project.encoded(native.status(args.candidate)).decode("utf-8"),end="")
            return 0
        require(args.project is None,"The nozzle-source candidate already binds its workbench project")
        command = laser_release.run_argv(args.candidate,args.approval_file,args.approval_sha256,args.evidence_root)
        return subprocess.run(command,cwd=project.PROJECT,check=False).returncode
    if options and options[0] not in OWN and not options[0].startswith("-"):
        return previous.main(options)
    args = parser().parse_args(options)
    storage.configure_process_storage()
    action = args.action
    if action in (None,"gui"):
        from .desktop import launch

        launch(getattr(args,"project",None))
        return 0
    if action == "doctor":
        data = previous.legacy.runtime_info() | {"version":VERSION,"backend_classes":model.ROUTES,
                                                  "native_launches":0}
    elif action == "robot-inspect":
        data = robot.inspect(args.source)
        if args.output:
            project.write_exclusive(project.output_directory(args.output),data)
            data = {k:v for k,v in data.items() if k != "moves"}
    elif action == "robot-project":
        data = robot_project(args.source,args.template,args.profile,args.output)
    elif action == "scan":
        data = research.scan(args.project,project.load_json(args.specs),args.output)
    elif action == "production-compare":
        if not args.no_figure:
            from ansys_simulation_agent.apdl_workbench.desktop import chart_runtime

            chart_runtime()
        data = production.compare(args.cases,args.output,probe_mm=args.probe_mm,stride=args.stride,figure=not args.no_figure)
    elif action == "reference":
        data = research.reference(args.project,args.output,last=args.last,backend=args.backend)
    elif action == "source-crosscheck":
        data = production.source_crosscheck(args.project,args.output)
    elif action in {"apdl-open","apdl-export","apdl-verify"}:
        from . import apdl_post, apdl_post_macros

        if action == "apdl-verify":
            data = apdl_post.verify_readback(args.directory)
        else:
            with apdl_post.sequence(archive=args.archive,candidate=args.candidate,evidence=args.evidence_root,index=args.index_sha256) as source:
                step = apdl_post.chosen_step(source,ordinal=args.frame,event=args.event,when=args.time)
                style = apdl_post_macros.Style(edges=not args.no_edges,deform=args.deform,
                                              limits=tuple(args.limits) if args.limits else None)
                options = {"key":args.field,"material":args.material,"style":style}
                if action == "apdl-open":
                    session = apdl_post.launch(source,step,**options)
                    print(f"APDL postprocessing directory: {session['work']}",file=sys.stderr,flush=True)
                    data = {"work":str(session["work"]),"pid":session["process"].pid,"readback":apdl_post.ready(session)}
                else:
                    data = apdl_post.export(source,step,args.output,**options)
    elif action == "compare-runs":
        from ansys_simulation_agent.apdl_workbench.desktop import chart_runtime

        chart_runtime()
        result = research.compare_runs(args.manifest,args.output,probe_mm=args.probe_mm,material=args.material)
        data = {"comparisons":list(result["cases"]),"output":str(args.output.resolve()),"native_starts":0}
    else:
        data = compile_action(action,args.project,backend=args.backend,output=args.output,build_dir=getattr(args,"build_dir",None))
        if isinstance(data,int):
            return data
    print(project.encoded(data).decode("utf-8"),end="")
    return 0
