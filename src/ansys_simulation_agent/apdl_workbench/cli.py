"""Shared desktop and command-line actions for APDL Workbench."""

import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_platform.paths import PROJECT, project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file

from . import VERSION, native, project, results


def resume_plan(path):
    candidate = project_path(path)
    release = project.load_json(candidate/"OFFLINE_RELEASE.json")
    if candidate.name.startswith("wb_"):
        release = native.verify(candidate)
        state = native.status(candidate)
        return {"signed_resume":False,"mode":release["mode"],"state":state,
                "recovery":"Variable-clock workbench runs expose formal joint checkpoint identities. Native resume of this release family requires a separate qualified candidate"}
    from ansys_simulation_agent.apdl_platform_phase2 import native as existing
    native.smp.configure(candidate)
    release = existing.verify(candidate)
    require(release.get("resume"),"Select a signed pure-thermal recovery release or a Workbench checkpoint source")
    return project.load_json(candidate/"SINGLE_RUN_REQUEST.json") | {"signed_resume":True,"resume_source":release["resume"]}


def resume_argv(path,grant,digest,evidence):
    source=project_path(path)
    require(resume_plan(source)["signed_resume"],"No qualified native restart publication for this selected run")
    return [sys.executable,"-I","-B","-X","utf8",str(source/"batch_entry.py"),"--native-thermal",
            "--approval-file",str(project_path(grant)),"--approval-sha256",digest,"--evidence-root",str(project_path(evidence))]


def write_ledger(dataset,path):
    def flatten(row,prefix=""):
        fields={}
        for key,value in row.items():
            if isinstance(value,dict) and key in {"increment","cumulative"}:
                fields.update(flatten(value,prefix+key+"_"))
            elif isinstance(value,(str,int,float,bool)) or value is None:
                fields[prefix+key]=value
        return fields
    target=project.output_directory(path)
    target.parent.mkdir(parents=True,exist_ok=True)
    if dataset.key.startswith("bpr"):
        pin=dataset.record["series"]["sha256"]
    else:
        pin=dataset.metadata.get("fields_sha256",dataset.metadata.get("evidence_index_sha256"))
    rows=[{"source_dataset":dataset.key,"source_sha256":pin,**flatten(r)} for r in dataset.series]
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with target.open("x",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return target


def runtime_info():
    config=storage.storage_paths()
    return {"version":VERSION,"project":str(PROJECT),"solver":str(native.smp.EXE),"solver_present":native.smp.EXE.is_file(),
            "python":sys.executable,"runtime_storage":str(config.storage_root),"run_root":str(config.mapdl_run_root),
            "free_space_GiB":config.free_space_gib,"mode":"OFFLINE_ENVIRONMENT_INSPECTION",
            "licensing":"The signed native entry performs official live lmutil and DPF handshake before the single-start claim"}


def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--version",action="version",version=VERSION)
    commands=cli.add_subparsers(dest="action")
    gui=commands.add_parser("gui")
    gui.add_argument("project",nargs="?")
    commands.add_parser("doctor")
    new=commands.add_parser("new")
    new.add_argument("project")
    new.add_argument("--id",required=True)
    new.add_argument("--title")
    new.add_argument("--template",default=project.TEMPLATE)
    clone=commands.add_parser("copy")
    clone.add_argument("project")
    clone.add_argument("output")
    clone.add_argument("--id",required=True)
    for action in ("validate","preview","build","plan","publish"):
        p=commands.add_parser(action)
        p.add_argument("project")
        if action in {"preview","build"}:
            p.add_argument("--output",required=action=="build")
        if action=="publish":
            p.add_argument("--build-dir")
    stage=commands.add_parser("thermal-stage")
    stage.add_argument("project")
    stage.add_argument("--output",required=True)
    transfer=commands.add_parser("structure-input")
    transfer.add_argument("candidate")
    transfer.add_argument("--evidence-root",required=True)
    transfer.add_argument("--index-sha256",required=True)
    transfer.add_argument("--output",required=True)
    transfer.add_argument("--subdivisions",type=int,nargs=3,default=(2,2,2))
    for action in ("status","run","resume"):
        p=commands.add_parser(action)
        p.add_argument("candidate")
        if action in {"run","resume"}:
            for flag in ("approval-file","approval-sha256","evidence-root"):
                p.add_argument("--"+flag,required=action=="run")
    result=commands.add_parser("results")
    mode=result.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo",choices=("bpr100","bpr150","bpr150_fine","bpr200","phase6_thermal","phase6_structure"))
    mode.add_argument("--candidate")
    result.add_argument("--evidence-root")
    result.add_argument("--index-sha256")
    result.add_argument("--frame",type=int)
    result.add_argument("--field")
    result.add_argument("--material",type=int)
    result.add_argument("--probe-mm",type=float,nargs=3)
    result.add_argument("--export-directory")
    result.add_argument("--vtu")
    result.add_argument("--ledger")
    audit=commands.add_parser("fibre-audit")
    audit.add_argument("--output")
    args=cli.parse_args(argv)
    storage.configure_process_storage()
    if args.action in (None,"gui"):
        from .desktop import launch
        launch(getattr(args,"project",None))
        return 0
    if args.action=="doctor":
        data=runtime_info()
    elif args.action=="new":
        p=project.save_project(args.project,project.make_project(args.id,args.title,template=args.template))
        data={"project":str(p),"sha256":sha_file(p)}
    elif args.action=="copy":
        p=project.save_project(args.output,project.copy_project(project.read_project(args.project),args.id))
        data={"project":str(p),"sha256":sha_file(p)}
    elif args.action=="validate":
        data=native.validate(args.project)
    elif args.action=="preview":
        model=native.compile_project(args.project)
        data=native.summary(model)
        if args.output:
            project.write_exclusive(project.output_directory(args.output),model.inputs())
    elif args.action=="build":
        if project.read_project(args.project)["mode"]=="STEADY_THERMAL":
            from .stages import steady_build
            data=steady_build(args.project,args.output)
        else:
            data={"build":str(native.build(args.project,args.output))}
    elif args.action=="plan":
        data=native.plan(args.project)
    elif args.action=="publish":
        root=native.publish(args.project,build_dir=args.build_dir)
        data=project.load_json(root/"SINGLE_RUN_REQUEST.json")
    elif args.action=="thermal-stage":
        from .stages import thermal_stage
        p=thermal_stage(args.project,args.output)
        data={"thermal_stage_project":str(p),"project_sha256":sha_file(p)}
    elif args.action=="structure-input":
        from .stages import prepare_structure
        d=results.NativeDataset(args.candidate,args.evidence_root,args.index_sha256)
        data=prepare_structure(d,args.output,args.subdivisions)
    elif args.action=="status":
        data=native.status(args.candidate)
    elif args.action=="run":
        command=native.run_signed(args.candidate,args.approval_file,args.approval_sha256,args.evidence_root)
        return subprocess.run(command,cwd=PROJECT,check=False).returncode
    elif args.action=="resume":
        if any((args.approval_file,args.approval_sha256,args.evidence_root)):
            require(all((args.approval_file,args.approval_sha256,args.evidence_root)),"Provide the complete formal continuation grant")
            command=resume_argv(args.candidate,args.approval_file,args.approval_sha256,args.evidence_root)
            return subprocess.run(command,cwd=PROJECT,check=False).returncode
        data=resume_plan(args.candidate)
    elif args.action=="fibre-audit":
        data=results.fibre_audit()
        if args.output:
            project.write_exclusive(project.output_directory(args.output),data)
        data={k:v for k,v in data.items() if k!="events"}
    else:
        if args.demo:
            d=results.open_dataset(args.demo)
        else:
            require(args.evidence_root and args.index_sha256,"Live archive requires a run directory and independent index SHA-256")
            d=results.NativeDataset(args.candidate,args.evidence_root,args.index_sha256)
        try:
            frame=d.frame((d.count if args.frame is None else args.frame)-1)
            field=args.field or next(iter(frame.fields))
            data=d.metadata|{"current_frame":frame.index+1,"event":frame.event,"exact_time_s":frame.time,
                "time_s":float(Fraction(frame.time)),"available_fields":list(frame.fields),
                "extrema":results.extrema(frame,field,args.material)}
            if args.probe_mm:
                data["probe"]=results.probe(frame,field,[project.si(x,"mm") for x in args.probe_mm],args.material)
            if args.export_directory:
                data["exported_bundle"]=str(results.export_bundle(frame,args.export_directory,name=field,material=args.material))
            if args.vtu:
                data["exported_vtu"]=str(results.export_vtu(frame,field,args.vtu,args.material))
            if args.ledger:
                data["exported_ledger"]=str(write_ledger(d,args.ledger))
        finally:
            if hasattr(d,"close"):
                d.close()
    print(project.encoded(data).decode("utf-8"),end="")
    return 0
