"""Independent moving sources on the existing exposed-face thermal compiler."""

from copy import copy, deepcopy
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_platform_phase6 import native_release
from ansys_simulation_agent.apdl_platform_smp.surface import save_lines
from ansys_simulation_agent.apdl_workbench import native, project
from ansys_simulation_agent.laser_source.exposed_mapping import LEGACY_CONTROL, TOPMOST, projected_gaussian_load


EXAMPLE = {
    "heads": [{"id": "head_a", "material": 1, "deposition_temperature_K": 298.15, "source": "Synthetic example"}],
    "sources": [{"id": "beam_a", "head_id": "head_a", "enabled": True, "radius_m": 0.001,
                 "cutoff_radius_ratio": 3., "offset_frame": "GLOBAL_XY", "offset_m": [0., 0.],
                 "surface": {"type": "TOPMOST"}, "active_kinds": ["deposit"],
                 "power": {"basis": "EFFECTIVE_W", "W": 0.08, "source": "Synthetic example"}}],
    "alternation": ["head_a"],
}


def _number(value, name, *, positive=False):
    require(type(value) in (float,int) and math.isfinite(value) and (value>0 if positive else value>=0),
            f"Invalid source value: {name}")
    return float(value)


def powers(source):
    setting=source["power"]
    basis=setting["basis"]
    require(basis in {"EFFECTIVE_W","NOMINAL_W_TIMES_ABSORPTIVITY"} and setting.get("source"),
            "Power and absorption need an explicit definition and source")
    if basis=="EFFECTIVE_W":
        require("absorptivity" not in setting,"Effective power must not be multiplied by a second absorption factor")
        return _number(setting["W"],"effective W")
    eta=_number(setting["absorptivity"],"absorptivity")
    require(0<=eta<=1,"Absorptivity outside [0,1]")
    return eta*_number(setting["W"],"nominal W")


def _intervals(source, edges):
    spans=[]
    for part in source.get("schedule",[]):
        a,b=Fraction(part["start_s"]),Fraction(part["stop_s"])
        require(a in edges and b in edges and a<b and (not spans or a>=spans[-1][1]),
                "Beam switching needs exact existing clock edges in chronological order; split the process events if needed")
        spans.append((a,b,_number(part.get("power_factor",1),"power factor")))
    return spans


def _direction(motion, t):
    points=np.asarray(motion.points_m,dtype=float)
    diffs=np.diff(points,axis=0)
    require(len(diffs)>0,"Direction-relative beam offset needs a moving, in-plane path")
    lengths=np.linalg.norm(diffs,axis=1)
    pos=float((t-motion.left_s)/(motion.right_s-motion.left_s))*lengths.sum()
    axis=diffs[min(np.searchsorted(np.cumsum(lengths),pos,side="right"),len(diffs)-1),:2]
    require(np.linalg.norm(axis)>1e-15,"Direction-relative source cannot follow vertical-only motion")
    axis=axis/np.linalg.norm(axis)
    return axis,np.array([-axis[1],axis[0]])


def _head_assignment(doc, directory):
    process=doc["laser_system"]
    head_rows=process["heads"]
    heads={r["id"]:r for r in head_rows}
    require(len(heads)==len(head_rows)>0 and all(isinstance(i,str) and i for i in heads),"Choose unique head IDs")
    cards=project.material_cards(doc, directory)
    for head in heads.values():
        require(type(head["material"]) is int and head["material"] in cards and head.get("source"),
                "Head material needs an original material card and process source")
        thermal=cards[head["material"]].get("thermal")
        require(thermal is not None and head["deposition_temperature_K"]==thermal["birth_K"],
                "Head deposition temperature must agree with its material version. Use a distinct card for a distinct birth temperature")
    require(doc["path"]["format"]=="events_si","Convert device targets to reviewed SI events before selecting active heads")
    cycle=process.get("alternation",[])
    require(len(set(cycle))==len(cycle) and set(cycle)<=set(heads),"Unknown or duplicate head in alternation")
    assigned={}
    cursor=0
    for event in doc["path"]["events"]:
        h=event.get("head_id")
        if event["kind"]=="deposit":
            track=event["layer"],event["track"]
            if h is None:
                if track not in assigned:
                    require(cycle,"Each deposition track requires a head or an explicit alternation sequence")
                    assigned[track]=cycle[cursor % len(cycle)]
                    cursor+=1
                h=assigned[track]
            prior=assigned.setdefault(track,h)
            require(prior==h and h in heads,"A head cannot change on a continuous deposition track")
            event["material"]=heads[h]["material"]
        require(h is None or h in heads,"Unknown event head")
        require(_number(event.get("laser_W",0),"legacy event power")==0,
                "With independently defined beams, all legacy event-level laser powers must be zero")
        event["head_id"]=h
    return heads


def remap(model, system):
    process=model.process
    grid=project.axes_of(model.doc["geometry"])
    mesh=SimpleNamespace(element_count=len(model.definition.element_ids),solid_connectivity=model.definition.connectivity+1,
                         node_coordinates_m=model.definition.node_xyz_m,x_coordinates_m=grid[0],y_coordinates_m=grid[1])
    events=model.doc["path"]["events"]
    require(len(events)==len(process.motions),"Head events do not match the physical process timeline")
    edges={process.intervals[0].left_s,*[step.right_s for step in process.intervals]}
    items=system["sources"]
    require(items and len({s["id"] for s in items})==len(items) and len(items)<=16,"One to sixteen unique beam IDs are supported")
    signed=[]
    for source in items:
        require(source["head_id"] in {h["id"] for h in system["heads"]} and type(source["enabled"]) is bool,
                "Source needs a known head and explicit enable state")
        require(source["offset_frame"] in {"GLOBAL_XY","PRINT_TANGENT_XY"} and len(source["offset_m"])==2 and
                all(type(v) in (int,float) and math.isfinite(v) for v in source["offset_m"]),"Invalid source offset frame")
        kinds=set(source.get("active_kinds",["deposit"]))
        require(kinds and kinds<={"deposit","travel","dwell"},"Laser activity must declare deposition, travel or dwell")
        radius=_number(source["radius_m"],"radius m",positive=True)
        cutoff=_number(source["cutoff_radius_ratio"],"cutoff ratio",positive=True)
        target=source.get("surface",{"type":"TOPMOST"})
        require(target["type"] in {"TOPMOST","FIXED_TOP_Z"},"Unsupported target surface")
        if target["type"]=="FIXED_TOP_Z":
            require(any(abs(z-target["z_m"])<=1e-12 for z in grid[2]),"Target z must identify a real grid plane")
        signed.append((source,powers(source),radius,cutoff,kinds,_intervals(source,edges),target))

    updated=[]
    for interval in process.intervals:
        motion=process.motions[interval.motion]
        left,right=interval.left_s,interval.right_s
        t=(left+right)/2
        combined={}
        descriptions=[]
        for source,power,radius,cutoff,kinds,clock,target in signed:
            if not source["enabled"] or events[interval.motion]["head_id"]!=source["head_id"] or motion.kind not in kinds:
                continue
            factor=next((p for a,b,p in clock if a<=t<b),0.) if clock else 1.
            if factor==0 or power==0:
                continue
            offset=np.asarray(source["offset_m"])
            if source["offset_frame"]=="PRINT_TANGENT_XY" and np.any(offset):
                f,n=_direction(motion,t)
                offset=offset[0]*f+offset[1]*n
            point=np.asarray(motion.position_at(t)[:2])+offset
            mode=TOPMOST if target["type"]=="TOPMOST" else LEGACY_CONTROL
            q,_,audit=projected_gaussian_load(mesh,model.definition.element_ids[interval.active],point,
                                             radius,power*factor,cutoff,float(grid[2][1]),policy=mode,target_z=target.get("z_m"))
            require(abs(audit["source_partition_residual_W"])<=1e-12 and abs(audit["FE_partition_residual_W"])<=1e-12,
                    f"Source {source['id']} optical/FE partition failed at step {interval.index}")
            for k,v in q.items():
                combined[k]=combined.get(k,0.)+v
            descriptions.append({"id":source["id"],"center_m":point.tolist(),"target":target,**audit})
        rates=math.fsum(x["P_FE_applied_total_W"] for x in descriptions)
        areas={(f.element_id,f.face_number):f.area_m2 for f in interval.convection_faces}
        integrated=math.fsum(value*areas[key] for key,value in combined.items())
        require(math.isclose(rates,integrated,abs_tol=1e-12,rel_tol=1e-12),"Combined source mapping does not close")
        updated.append(replace(interval,heat=combined,source_audit={"P_FE_applied_total_W":rates,
            "P_nominal_W":math.fsum(x["P_nominal_W"] for x in descriptions),"sources":descriptions,
            "FE_partition_residual_W":integrated-rates,"source_partition_residual_W":math.fsum(x["source_partition_residual_W"] for x in descriptions)}))
    return replace(process,intervals=tuple(updated))


def compile_project(path):
    source=Path(path).resolve(strict=True)
    return compile_document(project.read_project(source),source.parent)


def compile_document(original,directory):
    doc=deepcopy(original)
    _head_assignment(doc, directory)
    model=native.WorkbenchModel(doc,directory)
    model.process=remap(model,doc["laser_system"])
    return model


def build(path, output):
    model=compile_project(path)
    target=project.output_directory(output)
    target.mkdir(exist_ok=False,parents=True)
    doc=model.doc
    snapshot=native.snapshot(model)
    project.write_exclusive(target/"PROJECT.json",snapshot)
    project.write_exclusive(target/"PROCESS_INPUT.json",model.inputs())
    review=native.independent_reference(model,project.identity(snapshot),native.reference_code())[2]
    decks=target/"thermal"
    decks.mkdir()
    for name,lines in native_release.thermal_decks(model).items():
        save_lines(decks/name,lines)
    beam_energy={s["id"]:0. for s in doc["laser_system"]["sources"]}
    for r in model.process.intervals:
        for x in r.source_audit["sources"]:
            beam_energy[x["id"]]+=float(r.right_s-r.left_s)*x["P_FE_applied_total_W"]
    plan=native.summary(model)|{"scope":"OFFLINE_MULTIHEAD_MULTISOURCE","native_launches":0,
            "active_heads":[e["head_id"] for e in doc["path"]["events"]],"beam_energy_J":beam_energy,
            "independent_comparison":review,"apdl_command_directory":str(decks)}
    project.write_exclusive(target/"PLAN.json",plan)
    return plan


def bpr_equivalence(model):
    """Verify independent source superposition through the frozen BPR compatibility mapper."""
    sample_steps={1,model.steps//2,model.steps}
    checks=[]
    digest=sha256()
    energy={beam.name:0. for beam in model.sources}
    single_cases=[]
    for beam in model.sources:
        single=copy(model)
        single.sources=(beam,)
        single_cases.append(single)
    for step in range(1,model.steps+1):
        columns=model.columns(step)
        expected,ledger=model.heating(step,columns)
        combined={}
        sources=[]
        for single in single_cases:
            part,rows=single.heating(step,columns)
            for k,v in part.items():
                combined[k]=combined.get(k,0.)+v
            sources.extend(rows)
        require(combined==expected and sources==ledger,"Frozen dual-beam composition differs")
        for row in sources:
            energy[row["id"]]+=row["applied_W"]*float(model.dt)
        digest.update(project.encoded({"step":step,"loads":sorted((str(k),v) for k,v in combined.items()),"beams":sources}))
        if step in sample_steps:
            checks.append({"step":step,"time_s":str(step*model.dt),"mapped_faces":len(combined),"beam_ledger":sources})
    return {"provenance":"FROZEN_BPR_MAPPER_RIGHT_ENDPOINT","equivalence":"EXACT_SOURCE_SUM_AND_LEDGER",
            "verified_steps":model.steps,"per_step_load_and_ledger_stream_sha256":digest.hexdigest().upper(),
            "native_starts":0,"mapped_energy_J":energy,"samples":checks}
