"""Workbench V1.3 commands, with the frozen workbench available for older projects."""

import argparse
from pathlib import Path
import subprocess
import sys

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file
from ansys_simulation_agent.apdl_platform_phase6 import native_release
from ansys_simulation_agent.apdl_workbench import project, stages
from ansys_simulation_agent.apdl_workbench_v11 import cli as v11
from ansys_simulation_agent.apdl_workbench_v12 import apdl_post, apdl_post_macros, cli as previous

from . import VERSION, demos, post, recipe, result_cleanup, retention, thermal_tracks as thermal, track_release as release, workflow


def display(body):
    print(project.encoded(body).decode("utf-8"),end="")
    return 0


def main(argv=None):
    options = list(sys.argv[1:] if argv is None else argv)
    if options==["--version"]:
        print(VERSION)
        return 0
    storage.configure_process_storage()
    if not options or options[0]=="gui":
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("project",nargs="?")
        parser.add_argument("--native-candidate", type=Path)
        parser.add_argument("--evidence-root", type=Path)
        parser.add_argument("--index-sha256")
        args = parser.parse_args(options[1:])
        native_result = (args.native_candidate, args.evidence_root, args.index_sha256)
        if any(native_result) and (not all(native_result) or not release.follows(args.native_candidate)):
            parser.error("载入基板原生结果须同时提供候选、证据目录和独立索引 SHA-256")
        from .desktop import launch
        launch(args.project, native_result=native_result if all(native_result) else None)
        return 0
    if options[0]=="new":
        parser = argparse.ArgumentParser(description="Create a substrate and one track")
        parser.add_argument("project_id")
        parser.add_argument("output",type=Path)
        parser.add_argument("--title")
        parser.add_argument("--external",action="store_true",help="Use the pre-existing external-path template")
        args = parser.parse_args(options[1:])
        out = project.output_directory(args.output)
        doc = project.make_project(args.project_id,args.title) if args.external else thermal.compile_document(
            workflow.new_project(args.project_id,args.title),out.parent).doc
        project.write_exclusive(out,doc)
        return display({"project":str(out),"construction":"EXTERNAL_PATH" if args.external else "SUBSTRATE_TRACKS"})
    if options[0]=="production-study":
        from . import production_study

        parser = argparse.ArgumentParser(prog="production-study")
        for option in ("fine","medium","coarse","larger-step","output"):
            parser.add_argument("--"+option,type=Path,required=True)
        parser.add_argument("--window",nargs=2,action="append",required=True)
        parser.add_argument("--gradient-gauge-m",type=float,required=True)
        args = parser.parse_args(options[1:])
        report = production_study.run(args.fine,args.medium,args.coarse,args.larger_step,args.output,
                                      args.window,args.gradient_gauge_m)
        return display({"publication_ready":report["publication_ready"],"source":report["source"],"output":str(args.output)})
    if options[0]=="production-refine":
        from . import production_study

        parser = argparse.ArgumentParser(prog="production-refine")
        for option in ("candidate","space-reference","time-reference","output"):
            parser.add_argument("--"+option,type=Path,required=True)
        parser.add_argument("--window",nargs=2,action="append",required=True)
        parser.add_argument("--gradient-gauge-m",type=float,required=True)
        args = parser.parse_args(options[1:])
        report = production_study.refinement_round(args.candidate,args.space_reference,args.time_reference,args.output,
                                                    args.window,args.gradient_gauge_m)
        return display({"publication_ready":report["publication_ready"],"source":report["source"],"output":str(args.output)})
    if options[0]=="production-ingest-revision":
        from . import production_ingest

        parser = argparse.ArgumentParser(prog="production-ingest-revision")
        parser.add_argument("--mesh-proof", type=Path, required=True)
        parser.add_argument("--first-step-diagnosis", type=Path, required=True)
        args = parser.parse_args(options[1:])
        root = production_ingest.publish(args.mesh_proof, args.first_step_diagnosis)
        return display(project.load_json(root/"SINGLE_RUN_REQUEST.json"))
    if options[0] in {"plan","validate","preview","estimate","build","publish"}:
        args = previous.parser().parse_args(options)
        if recipe.KEY in project.load_json(args.project):
            require(args.backend in (None,"AUTO","SPARSE_REFERENCE"),"基板项目使用有界稀疏参考及 Batch-SMP 原生通道")
            if args.action=="build":
                return display(thermal.build(args.project,args.output))
            if args.action=="publish":
                require(args.build_dir is None,"基板发布从当前已保存项目直接重编译并签名")
                root = release.publish(args.project)
                return display(project.load_json(root/"SINGLE_RUN_REQUEST.json"))
            compiled = thermal.compile_document(project.read_project(args.project),args.project.resolve().parent)
            data = thermal.plan(compiled)
            if args.action == "estimate":
                model = compiled.model
                data["resource_estimate"] = release.resource_plan(model,thermal.decks_for(model),model.rows())
                data["current_disk"] = retention.disk_warning(data["resource_estimate"],model.resources)
            if args.output:
                project.write_exclusive(project.output_directory(args.output),data)
            return display(data)
    if options[0] == "thermal-stage":
        parser = argparse.ArgumentParser(prog="thermal-stage")
        parser.add_argument("project")
        parser.add_argument("--output",required=True)
        args = parser.parse_args(options[1:])
        if recipe.KEY in project.read_project(args.project):
            path = workflow.thermal_stage(args.project,args.output)
            return display({"thermal_stage_project":str(path),"project_sha256":sha_file(path)})
    if options[0] == "structure-input":
        parser = argparse.ArgumentParser(prog="structure-input")
        parser.add_argument("candidate")
        parser.add_argument("--evidence-root",required=True)
        parser.add_argument("--index-sha256",required=True)
        parser.add_argument("--output",required=True)
        parser.add_argument("--subdivisions",type=int,nargs=3,default=(2,2,2))
        args = parser.parse_args(options[1:])
        if release.follows(args.candidate):
            source = post.Dataset(args.candidate,args.evidence_root,args.index_sha256)
            return display(stages.prepare_structure(source,args.output,args.subdivisions))
    if options[0] == "test-cleanup":
        parser = argparse.ArgumentParser(prog="test-cleanup")
        parser.add_argument("candidate",type=Path)
        parser.add_argument("--evidence-root",required=True,type=Path)
        parser.add_argument("--index-sha256",required=True)
        parser.add_argument("--apply",action="store_true",help="Remove the reviewed TEST result payload")
        args = parser.parse_args(options[1:])
        return display(result_cleanup.test_run(args.candidate,args.evidence_root,args.index_sha256,apply=args.apply))
    if options[0] == "production-replay":
        from . import production_recovery

        parser = argparse.ArgumentParser(prog="production-replay")
        parser.add_argument("candidate",type=Path)
        parser.add_argument("--evidence-root",type=Path,required=True)
        parser.add_argument("--index-sha256",required=True)
        parser.add_argument("--after",type=int,required=True)
        parser.add_argument("--last",type=int,required=True)
        args = parser.parse_args(options[1:])
        root = production_recovery.publish(args.candidate,args.evidence_root,args.index_sha256,args.after,args.last)
        return display(project.load_json(root/"SINGLE_RUN_REQUEST.json"))
    if options[0] == "production-resume-stopped":
        from . import production_resume

        parser = argparse.ArgumentParser(prog="production-resume-stopped")
        parser.add_argument("candidate", type=Path)
        parser.add_argument("--evidence-root", type=Path, required=True)
        parser.add_argument("--index-sha256", required=True)
        parser.add_argument("--resource-pressure", type=Path, required=True)
        args = parser.parse_args(options[1:])
        root = production_resume.publish(args.candidate, args.evidence_root, args.index_sha256, args.resource_pressure)
        return display(project.load_json(root / "SINGLE_RUN_REQUEST.json"))
    if len(options) > 1 and options[0] in {"run", "status"} and Path(options[1]).name.startswith("wb13_substrate_continue_"):
        from . import production_resume
        from ansys_simulation_agent.apdl_workbench_v11 import recovery

        args = v11.parser().parse_args(options)
        if args.action == "status":
            return display(recovery.status(args.candidate))
        require(args.project is None, "候选已绑定基板项目，无须再传项目参数")
        return subprocess.run(production_resume.run_argv(args.candidate, args.approval_file, args.approval_sha256, args.evidence_root),
                              cwd=project.PROJECT, check=False).returncode
    if len(options)>1 and options[0] in {"run","status"} and release.follows(options[1]):
        args = v11.parser().parse_args(options)
        if args.action=="status":
            return display(release.status(args.candidate))
        require(args.project is None,"候选已绑定基板项目，无须再传项目参数")
        return subprocess.run(release.run_argv(args.candidate,args.approval_file,args.approval_sha256,args.evidence_root),
                              cwd=project.PROJECT,check=False).returncode
    if options[0] in {"apdl-open","apdl-export"}:
        from . import production_view

        args = previous.parser(extra_archives=demos.SAMPLES).parse_args(options)
        if args.archive in demos.SAMPLES or args.candidate and release.follows(args.candidate):
            with production_view.sequence(archive=args.archive,candidate=args.candidate,evidence=args.evidence_root,index=args.index_sha256) as source:
                step = apdl_post.chosen_step(source,ordinal=args.frame,event=args.event,when=args.time)
                options_for_plot = {"key":args.field,"material":args.material,"style":apdl_post_macros.Style(
                    edges=not args.no_edges,deform=args.deform,limits=tuple(args.limits) if args.limits else None)}
                if args.action=="apdl-open":
                    session = apdl_post.launch(source,step,**options_for_plot)
                    return display({"work":str(session["work"]),"readback":apdl_post.ready(session)})
                return display(post.export(source,step,args.output,**options_for_plot))
    return previous.main(options)
