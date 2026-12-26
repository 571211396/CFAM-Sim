"""CFAM-Sim 1.4.0 | Continuous Fiber Additive Manufacturing Simulator"""

import argparse
from pathlib import Path
import sys

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_workbench import native, project
from ansys_simulation_agent.apdl_workbench_v11 import recovery
from ansys_simulation_agent.apdl_workbench_v12 import apdl_post
from ansys_simulation_agent.apdl_workbench_v13 import cli as legacy, production_model

from . import (
    VERSION, analysis, continuation, material_tables, model, radiation_revision, registry, release,
    structure, structure_dyadic, structure_live, structure_production, thermal_convergence,
    thermal_dyadic, thermal_interruption_resume, thermal_publication,
)


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("--version",action="version",version="CFAM-Sim 1.4.0")
    actions = root.add_subparsers(dest="command",required=True)

    def command(name, parameters=(), options=()):
        sub = actions.add_parser(name)
        for parameter in parameters:
            sub.add_argument(parameter,type=Path)
        for flags,args in options:
            sub.add_argument(*flags,**args)
        return sub

    command("gui").add_argument("project",type=Path,nargs="?")
    new = command("new",options=((("--title",),{}),))
    new.add_argument("project_id")
    new.add_argument("output",type=Path)
    for name in ("plan","validate","estimate","publish","candidate"):
        command(name,("project",))
    for name in ("build","thermal-stage"):
        command(name,("project","output"))
    importer = command("material-import",("project","table","output"),
        ((("--material",),{"type":int,"required":True}),(("--sheet",),{}),
         (("--effective-density",),{"action":"store_true"})))
    importer.description = "CSV 或 XLSX，温度统一保存为 K"
    command("status",("candidate",))
    command("run",("candidate","author_record"))
    command("approval",("candidate",))
    command("confirm",("candidate",))
    origin = ((("--evidence",),{"type":Path}),(("--index-sha256",),{}))
    settings = origin+((("--material",),{"type":int}),(("--xyz-mm",),{"type":float,"nargs":3,"required":True}))
    command("post",("candidate",),origin)
    command("radiation-revision",("candidate",),origin)
    command("thermal-coordinate-revision",("candidate",),origin)
    command("thermal-convergence-revision",("candidate","review"),origin)
    command("resume-interrupted-publish",("review",))
    command("history",("candidate","output"),settings+((("--radius-mm",),{"type":float,"default":1.}),
                (("--threshold-K",),{"type":float}),(("--field",),{})))
    command("compare",("candidate","other","output"),settings+((("--field",),{"required":True}),
                (("--other-index-sha256",),{}),(("--other-evidence",),{"type":Path})))
    command("compare-field",("candidate","other","output"),origin+((("--field",),{"required":True}),
                (("--material",),{"type":int}),(("--step",),{"type":int}),(("--other-step",),{"type":int}),
                (("--other-index-sha256",),{}),(("--other-evidence",),{"type":Path})))
    command("apdl-export",("candidate","output"),origin+((("--step",),{"type":int}),
                (("--time",),{}),(("--event",),{}),(("--field",),{}),(("--material",),{"type":int})))
    command("structure-publish",("candidate",),origin+((("--steps",),{"nargs":"+","type":int}),
                (("--z-children",),{"choices":structure.THICKNESS_SUBDIVISIONS,"type":int})))
    command("structure-revision",("candidate","evidence"))
    command("structure-coordinate-revision",("candidate",))
    command("replay",("candidate","output"),origin+((("--checkpoint",),{"required":True,"type":int}),))
    command("resume-publish",("candidate",),origin+((("--checkpoint",),{"required":True,"type":int}),
                (("--last",),{"required":True,"type":int}),(("--pressure-evidence",),{"type":Path})))
    command("clean-test",("candidate",),((("--keep-checkpoint",),{"action":"append","type":int,"default":[]}),
                (("--apply",),{"action":"store_true"})))
    return root


def main(argv=None):
    options = list(sys.argv[1:] if argv is None else argv)
    if options and options[0]=="v13":
        return legacy.main(options[1:])
    args = parser().parse_args(options or ["gui"])
    action = args.command
    storage.configure_process_storage()
    if action=="gui":
        from .desktop import launch
        launch(args.project)
        return 0
    if action=="new":
        doc = model.compile_document(model.new_project(args.project_id,args.title),args.output.resolve().parent).doc
        path = project.save_project(args.output,doc)
        return legacy.display({"project":str(path),"mode":doc["mode"],"construction":"PARAMETRIC_SUBSTRATE_TRACKS"})
    if action in {"plan","validate","estimate","build","publish","candidate","material-import","thermal-stage"}:
        path = args.project.resolve(strict=True)
        original = project.read_project(path)
        if action=="material-import":
            copied = material_tables.with_table(original,path.parent,args.material,args.table,sheet=args.sheet,
                                                effective_density=args.effective_density)
            compiled = model.compile_document(copied,path.parent)
            return legacy.display({"project":str(project.save_project(args.output,native.snapshot(compiled.model))),
                                   "materials_with_tables":model.plan(compiled)["material_table_points"]})
        if action=="candidate":
            candidate = registry.latest(path)
            return legacy.display({"candidate":str(candidate) if candidate else None})
        if action=="publish":
            root = thermal_publication.publish(path)
            registry.associate(path,root)
            return legacy.display(project.load_json(root/"SINGLE_RUN_REQUEST.json"))
        if action=="build":
            return legacy.display(thermal_publication.build(path,args.output))
        compiled = model.compile_document(original,path.parent)
        if action=="thermal-stage":
            doc = model.thermal_stage(compiled,path)
            return legacy.display({"project":str(project.save_project(args.output,doc)),"sequence":doc["sequence"]})
        summary = thermal_publication.plan(compiled)
        if action=="estimate":
            m = compiled.model
            summary["resource_estimate"] = release.budget(m,production_model.compiled_decks(m))
        return legacy.display(summary)
    if action=="resume-interrupted-publish":
        root = thermal_interruption_resume.publish(args.review)
        parent = Path(project.load_json(root/"OFFLINE_RELEASE.json")["resume"]["candidate"])
        associate_thermal_derivative(root,parent)
        return legacy.display(project.load_json(root/"SINGLE_RUN_REQUEST.json"))
    candidate = args.candidate.resolve(strict=True)
    module = registry.channel(candidate)
    require(module is not None,"历史候选使用 v13 子命令")
    if action=="run":
        report = registry.run(candidate,args.author_record)
        legacy.display(report)
        return report["controller_exit_code"]
    if action=="status":
        return legacy.display(registry.status(candidate))
    if action=="confirm":
        from ansys_simulation_agent.consent import confirm
        return legacy.display({"author_record": str(confirm(candidate))})
    if action=="approval":
        module.verify(candidate)
        request = project.load_json(candidate/"SINGLE_RUN_REQUEST.json")
        return legacy.display(request["standalone_approval_json"])
    if action=="clean-test":
        return legacy.display(registry.clean_test(candidate,keep=args.keep_checkpoint,apply=args.apply))
    if action=="radiation-revision":
        root = radiation_revision.publish(*registry.origin(candidate,evidence=args.evidence,digest=args.index_sha256))
        return legacy.display(project.load_json(root/"SINGLE_RUN_REQUEST.json"))
    if action in {"thermal-coordinate-revision","thermal-convergence-revision"}:
        origin = registry.origin(candidate,evidence=args.evidence,digest=args.index_sha256)
        if action=="thermal-coordinate-revision":
            root = thermal_dyadic.publish(*origin)
        else:
            root = thermal_convergence.publish(*origin,args.review)
        associate_thermal_derivative(root,root)
        return legacy.display(project.load_json(root/"SINGLE_RUN_REQUEST.json"))
    if action=="structure-revision":
        root = structure_live.revise(candidate,args.evidence)
        return legacy.display(project.load_json(root/"SINGLE_RUN_REQUEST.json"))
    if action=="structure-coordinate-revision":
        root = structure_dyadic.publish(candidate)
        return legacy.display(project.load_json(root/"SINGLE_RUN_REQUEST.json"))
    source = registry.open_result(candidate,evidence=args.evidence,digest=args.index_sha256)
    if action=="post":
        return legacy.display(source.metadata)
    if action=="structure-publish":
        require(not source.structural,"请选择实际热–固化结果")
        root = structure_production.publish(source,steps=args.steps,z_children=args.z_children)
        return legacy.display(project.load_json(root/"SINGLE_RUN_REQUEST.json"))
    if action=="replay":
        require(module in (release,*registry.NODAL_THERMAL_CHANNELS),"请选择原始热阶段运行")
        return legacy.display(recovery.offline_replay(source,args.checkpoint,args.output))
    if action=="resume-publish":
        require(module in (release,radiation_revision),"请选择正式原始热阶段运行")
        root = continuation.publish(source.candidate,source.evidence,source.identity,args.checkpoint,args.last,args.pressure_evidence)
        return legacy.display(project.load_json(root/"SINGLE_RUN_REQUEST.json"))
    if action=="apdl-export":
        sequence = analysis.NativeSequence(source)
        if args.step is None and args.time is None and args.event is None:
            args.step = source.count
        position = apdl_post.chosen_step(sequence,ordinal=args.step,when=args.time,event=args.event)
        return legacy.display(apdl_post.export(sequence,position,args.output,key=args.field,material=args.material,
                                               style=analysis.AutoFitStyle()))
    if action=="compare-field":
        other = registry.open_result(args.other,evidence=args.other_evidence,digest=args.other_index_sha256)
        frames = [d.frame((n if n is not None else d.count)-1) for d,n in ((source,args.step),(other,args.other_step))]
        return legacy.display(analysis.field_comparison(frames,args.field,args.output,material=args.material))
    xyz = [value/1000 for value in args.xyz_mm]
    if action=="compare":
        other = registry.open_result(args.other,evidence=args.other_evidence,digest=args.other_index_sha256)
        table = analysis.compare(source,other,xyz,args.field,args.material)
    else:
        table = analysis.history(source,xyz,material=args.material,radius=args.radius_mm/1000,threshold=args.threshold_K,field=args.field)
    return legacy.display({"output":str(analysis.export(table,args.output)),
                           **{key:value for key,value in table.items() if key!="rows"}})


def associate_thermal_derivative(root,snapshot):
    sequence = project.read_project(snapshot/native.MODEL).get("sequence",{})
    if "origin" in sequence:
        path = Path(sequence["origin"])
        if path.is_file():
            compiled = model.compile_document(project.read_project(path),path.parent)
            if project.identity(native.snapshot(compiled.model))==sequence["parent_project_sha256"]:
                registry.associate(path,root)
