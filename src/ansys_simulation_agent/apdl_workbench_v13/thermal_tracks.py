"""Model and stage adapter for editable substrate projects."""

from copy import deepcopy
import math
from pathlib import Path

from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase6 import native_release
from ansys_simulation_agent.apdl_platform_smp.surface import num, save_lines
from ansys_simulation_agent.apdl_workbench import native, project, stages
from ansys_simulation_agent.apdl_workbench_v12 import model as previous

from . import parametric, production_geometry, recipe, thermal, track_mesh

NATIVE_MODES = {"DEPOSITION_THERMAL", "THERMAL_CURE", "COUPLED"}


class Model(thermal.Model):
    def surface_deck(self, frame):
        # SURF152 uses KEYOPT(8)=2 for film and =1 for laser flux. Each
        # element type gets its own zero-thickness real-constant set.
        yield from ("ET,2,152","KEYOPT,2,4,1","KEYOPT,2,5,0","KEYOPT,2,8,2","KEYOPT,2,13,1",
                    "ET,3,152","KEYOPT,3,4,1","KEYOPT,3,5,0","KEYOPT,3,8,1",
                    f"MP,DENS,{self.face_material},0",f"MAT,{self.face_material}","R,2","R,3")
        for eid, kind, face, value in self.surfaces(frame):
            yield f"TYPE,{kind}"
            yield f"REAL,{kind}"
            yield f"EN,{eid},"+",".join(map(str,face.node_ids))
            if kind == 2:
                yield f"SFE,{eid},1,CONV,0,{num(value)}"
                yield f"SFE,{eid},1,CONV,2,{num(self.surface_ambient(face))}"
            else:
                yield f"SFE,{eid},1,HFLUX,0,{num(value)}"
        yield "ALLSEL,ALL"


def initialize_hgen(commands):
    """Define each queried HGEN slot while only the solid type is selected."""
    require(tuple(commands[:3]) == ("ESEL,S,TYPE,,1", "BFEDELE,ALL,HGEN", "ALLSEL,ALL"),
            "未知的 HGEN 命令格式，不能证明零槽及载荷选择集")
    return (*commands[:2], "BFE,ALL,HGEN,1,0", *commands[2:])


def compile_document(original, directory):
    doc = deepcopy(original)
    require(doc["mode"] in {"DEPOSITION_THERMAL", "THERMAL_CURE", "COUPLED", "THERMAL_STRESS", "THERMAL_CURE_RESIDUAL"}
            and doc["case_class"] in {"validation", "calibration", "prediction"}, "请选择包含沉积活动域的物理模式和用途")
    if doc[recipe.KEY]["schema"] == recipe.SCHEMA:
        return thermal.compile_document(doc, directory)
    layout = parametric.resolve(doc)
    doc["boundaries"]["initial_K"] = layout.initial
    process,heads,loads = track_mesh.compile_process(layout,doc)
    from . import retention
    saved = retention.policy(doc,process)
    doc["solver"]["checkpoint_steps"] = saved["steps"]
    directory = Path(directory)
    cards = project.material_cards(doc,directory)
    used = set(map(int,process.mesh.material_ids))
    require(used <= cards.keys(), f"缺少材料卡 {sorted(used-cards.keys())}")
    cards = {i:cards[i] for i in sorted(used)}
    previous.material_families(cards,doc["mode"])
    if doc["case_class"] == "prediction":
        require(all(c["classification"]!="SYNTHETIC_BENCHMARK" for c in cards.values()) and doc.get("baseline_evidence"),
                "科研预测需要实际或有适用依据的材料卡，以及独立基准证据")
    for pin in doc.get("baseline_evidence",[]):
        verified_sha((directory/pin["path"]).resolve(strict=True),pin["sha256"])
    properties = {i:project.thermal_properties(c["thermal"]) for i,c in cards.items()}
    for head in heads.values():
        mid = head["material"]
        require(mid in properties and head["deposition_temperature_K"]==properties[mid].birth_K,
                "所用打印头需绑定参加沉积的材料及对应出生温度")
    for mid,card in cards.items():
        if doc["mode"] in project.CURE_MODES:
            project.material_cure(card,directory,feedback=doc["mode"]!="THERMAL_CURE",purpose=doc["case_class"])
        if doc["mode"] in project.STRUCTURE_MODES:
            require(card.get("mechanical"),f"材料 {mid} 缺少力学卡")
    if doc["solver"].get("thermal_channel") == production_geometry.CHANNEL:
        from .production_model import Model as ProductionModel
        m = ProductionModel(doc,directory,layout,process,cards,properties)
    else:
        m = Model(doc,directory,layout,process,cards,properties)
    return thermal.Compiled(doc,layout,process,m,loads)


def plan(compiled):
    body = thermal.plan(compiled)
    revised = compiled.doc[recipe.KEY]["schema"] == parametric.SCHEMA
    if revised:
        for row, track in zip(body["tracks"],compiled.layout.tracks,strict=True):
            length = math.dist(track.start,track.end)
            row.update(length_m=length, width_m=track.width, height_m=track.height,
                       bearing_deg=math.degrees(math.atan2(track.end[1]-track.start[1],track.end[0]-track.start[0])),
                       nominal_strip_volume_m3=length*track.width*track.height)
        body["native_release_eligible_mode"] = compiled.doc["mode"] in NATIVE_MODES
        from . import retention
        body["retention"] = retention.policy(compiled.doc,compiled.process)
        if getattr(compiled.model,"production",False):
            body["thermal_channel"] = "PRODUCTION"
            body["independent_reference"] = "FULL_INCREMENTAL_CSR_SPARSE_HEX8"
            body["potential_exposed_faces"] = len(compiled.model.faces.faces)
    return body


def thermal_stage(path, output):
    path = Path(path).resolve(strict=True)
    model = compile_document(parametric.upgrade(project.read_project(path)),path.parent).model
    mode = model.doc["mode"]
    require(mode in project.STRUCTURE_MODES, "先在项目中选择热应力或热–固化–结构模式")
    stages.mechanics_library(model,thermal_only=mode=="THERMAL_STRESS")
    require(model.settings.get("fixture",{}).get("type") in {"clamp_all","clamp_base"},
            "结构传递需要选择底面夹持或全边界夹持")
    doc = native.snapshot(model)
    doc["sequence"] = {"structural_mode":mode, "parent_project_sha256":project.identity(model.doc), "origin":str(path)}
    doc["mode"] = "COUPLED" if mode=="THERMAL_CURE_RESIDUAL" else "DEPOSITION_THERMAL"
    doc["project_id"] = model.doc["project_id"][:34]+"_heat"
    return project.save_project(output,doc)


def decks_for(model):
    if getattr(model,"production",False):
        from .production_model import compiled_decks
        return compiled_decks(model)
    return native_release.thermal_decks(model)


def build(path, output):
    path = Path(path).resolve(strict=True)
    compiled = compile_document(parametric.upgrade(project.read_project(path)),path.parent)
    out = project.output_directory(output)
    out.mkdir(parents=True,exist_ok=False)
    project.write_exclusive(out/native.MODEL,native.snapshot(compiled.model))
    project.write_exclusive(out/"PROCESS_INPUT.json",compiled.model.inputs())
    target = out/"thermal"
    target.mkdir()
    for name,lines in decks_for(compiled.model).items():
        save_lines(target/name,lines)
    body = plan(compiled) | {"project_sha256":sha_file(path),"build":str(out)}
    project.write_exclusive(out/"PLAN.json",body)
    return body
