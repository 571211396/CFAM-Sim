"""Bind production density, chemistry, geometry and boundary loads to one clock."""

from copy import deepcopy
from functools import cached_property
from pathlib import Path

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require, verified_sha
from ansys_simulation_agent.apdl_platform_smp.surface import num
from ansys_simulation_agent.apdl_workbench import native, project, stages
from ansys_simulation_agent.apdl_workbench_v12 import model as common
from ansys_simulation_agent.apdl_workbench_v13 import parametric, recipe, retention, thermal, thermal_tracks, track_mesh, workflow
from ansys_simulation_agent.apdl_workbench_v13 import production_model as stable

from .heat import ProductionHeat, Radiation, SurfaceCoupler, exchange_scale
from .material_tables import ThermalLaw, table_commands


MODES = thermal_tracks.NATIVE_MODES | project.STRUCTURE_MODES


def new_project(identifier, title=None):
    doc = workflow.new_project(identifier,title)
    doc["workbench_thermal_engine"] = "V14"
    doc["solver"]["thermal_channel"] = "PRODUCTION"
    doc["resources"] = stable.DEFAULTS.copy()
    return doc


class Model(stable.Model):
    def __init__(self, doc, directory, layout, process, cards, laws):
        self.laws = laws
        self.radiation = Radiation.parse(doc["boundaries"],laws,layout.initial)
        super().__init__(without_radiation(doc),directory,layout,process,cards,
                         {mid:law.base for mid,law in laws.items()})
        self.doc = doc

    def reference_heat(self, mesh, materials, ambient, film, layout):
        return ProductionHeat(mesh,self.laws,ambient,film,layout,self.radiation)

    @property
    def uses_nonlinear_balance(self):
        return self.physics.variable or self.radiation is not None

    def coupler(self, pin, *, scheme=None):
        existing = super().coupler(pin,scheme=scheme)
        if not self.uses_nonlinear_balance:
            return existing
        return SurfaceCoupler(existing.points,existing.card,existing.policy,existing.controls)

    @cached_property
    def reactive_cells(self):
        active = [mid for mid,card in self.cards.items() if card.get("cure",{}).get("reactive")]
        return (np.isin(self.definition.material_ids,active) if self.doc["mode"] in project.CURE_MODES
                else np.zeros(len(self.conn),dtype=bool))

    def energy_scale(self, ledger):
        return exchange_scale(ledger,include_surface=self.uses_nonlinear_balance)

    def inputs(self):
        return super().inputs() | {
            "thermal_law": "CENTROID_LINEAR_MP_TABLE_AND_CENTROID_SENSIBLE_ENTHALPY",
            "boundary_exchange":self.doc["boundaries"].get("radiation",{"enabled":False}),
        }

    def solid_deck(self):
        for line in super().solid_deck():
            if line.startswith("MP,"):
                _,label,mid,_ = line.split(",")
                if label == "DENS":
                    yield from self.laws[int(mid)].commands(int(mid))
                continue
            yield line
            if line == "KEYOPT,1,15,1":
                yield "KEYOPT,1,16,0"

    @cached_property
    def radiant_sections(self):
        if not self.radiation:
            return {}
        groups = {}
        for i,face in enumerate(self.faces.faces):
            if (self.layout.bottom["type"] == "ADIABATIC" and face.normal[2] < -.5
                    and abs(face.centroid_m[2]-self.layout.origin[2]) <= recipe.TOL):
                continue
            for node in stable.sections(1,self.steps+1,int(self.faces.begin[i]),int(self.faces.end[i])):
                groups.setdefault(node,[]).append(i)
        return groups

    def radiant_ids(self, frame):
        ids = [i for node in stable.section_path(1,self.steps+1,frame.index)
               for i in self.radiant_sections.get(node,())]
        return np.array(sorted(ids),dtype=np.intp)

    def radiant_face_number(self, indices):
        return len(self.conn)+2*len(self.faces.faces)+1+indices

    def film_assets(self):
        yield from super().film_assets()
        for section,indices in self.radiant_sections.items():
            commands = []
            for i in indices:
                eid = self.radiant_face_number(i)
                face = self.faces.faces[i]
                commands.extend((f"EN,{eid},"+",".join(map(str,face.node_ids)),
                    f"SFE,{eid},1,CONV,0,{-self.face_material-1}",
                    f"SFE,{eid},1,CONV,2,{num(self.radiation.environment_K)}"))
            yield f"rad_group{section}.inp", commands

    def surface_deck(self, frame):
        yield from super().surface_deck(frame)
        groups = [node for node in stable.section_path(1,self.steps+1,frame.index) if node in self.radiant_sections]
        if groups:
            mid = self.face_material+1
            yield from ("ET,4,152","KEYOPT,4,4,1","KEYOPT,4,5,0","KEYOPT,4,8,3","KEYOPT,4,13,1",
                        "R,4",f"MP,DENS,{mid},0")
            yield from table_commands(mid,self.radiation.grid_K,{"HF":self.radiation.coefficient})
            yield from ("TYPE,4","REAL,4",f"MAT,{mid}")
            yield from (f"/INPUT,rad_group{node},inp" for node in groups)
            yield "ALLSEL,ALL"

    def surfaces(self, frame):
        return range(len(super().surfaces(frame)) + len(self.radiant_ids(frame)))

    def commands(self, step):
        data = super().commands(step)
        if self.radiation:
            post = data[f"post{self.tag(step)}.inp"]
            post[post.index("ESEL,S,TYPE,,2,3")] = "ESEL,S,TYPE,,2,4"
        return data


def without_radiation(doc):
    return doc | {"boundaries":{key:value for key,value in doc["boundaries"].items() if key!="radiation"}}


def compile_document(original, directory):
    doc = parametric.upgrade(original)
    mode = doc["mode"]
    require(mode in MODES and doc["case_class"] in {"validation","calibration","prediction"},
            "请选择沉积热、固化、热反馈或顺序结构")
    require(doc["solver"].get("thermal_channel") == "PRODUCTION",
            "V1.4 开发通道须选 PRODUCTION 及显式生产资源配置")
    require(not doc["solver"].get("independent_refinement"),"新版验证候选使用签名生产网格")
    layout = parametric.resolve(doc)
    doc["boundaries"]["initial_K"] = layout.initial
    legacy = without_radiation(doc)
    ambient = common.boundaries(legacy)["ambient_K"]
    require(layout.bottom["type"] != "CONVECTION" or layout.bottom["ambient_K"] <= ambient,
            "基板底面可散热。较热底面流体属于已取消的基板加热功能")
    # The stock geometry compiler checks the legacy physics name. Geometry and
    # activation use the same thermal timeline for all six Workbench selections.
    geometry_input = legacy | {"mode":"DEPOSITION_THERMAL"}
    process,heads,loads = track_mesh.compile_process(layout,geometry_input)
    for key in ("geometry","path","existing"):
        doc[key] = geometry_input[key]
    doc["solver"]["checkpoint_steps"] = retention.policy(doc,process)["steps"]
    directory = Path(directory)
    cards = project.material_cards(doc,directory)
    used = set(map(int,process.mesh.material_ids))
    require(used <= cards.keys(),f"缺少参与网格的材料 {sorted(used-cards.keys())}")
    cards = {mid:cards[mid] for mid in sorted(used)}
    for card in cards.values():
        if card.get("cure") is None:
            card.pop("cure",None)
            if card.get("polymer_family") in {"THERMOPLASTIC","NON_POLYMER"}:
                card["cure"] = {"reactive":False}
    common.material_families(cards,mode)
    if doc["case_class"] == "prediction":
        require(doc.get("baseline_evidence") and all(c["classification"]!="SYNTHETIC_BENCHMARK" for c in cards.values()),
                "科研预测需要非合成材料及独立验证依据")
    for pin in doc.get("baseline_evidence",[]):
        verified_sha((directory/pin["path"]).resolve(strict=True),pin["sha256"])
    laws = {mid:ThermalLaw(card["thermal"],mode=mode,ambient=ambient) for mid,card in cards.items()}
    for head in heads.values():
        law = laws[head["material"]]
        require(head["deposition_temperature_K"] == law.base.birth_K,"打印头出生温度和材料卡不一致")
    for mid,card in cards.items():
        if mode in project.CURE_MODES:
            project.material_cure(card,directory,feedback=mode!="THERMAL_CURE",purpose=doc["case_class"])
        if mode in project.STRUCTURE_MODES:
            require(card.get("mechanical"),f"材料 {mid} 缺少力学卡")
            spec = stages.card_entry(card,mode=="THERMAL_STRESS")
            if mode!="THERMAL_STRESS" and not card["cure"]["reactive"]:
                require("gel_alpha" not in spec and spec["chemical"]["definition"]=="NONE",
                        f"惰性材料 {mid} 不能配置凝胶及固化收缩")
    model = Model(doc,directory,layout,process,cards,laws)
    return thermal.Compiled(doc,layout,process,model,loads)


def thermal_stage(compiled, origin):
    model = compiled.model
    mode = model.doc["mode"]
    require(mode in project.STRUCTURE_MODES,"请选择热应力或热–固化–结构")
    require(model.settings.get("fixture",{}).get("type") in {"clamp_all","clamp_base"},
            "顺序结构需要明确夹持方式")
    stages.mechanics_library(model,thermal_only=mode=="THERMAL_STRESS")
    doc = deepcopy(native.snapshot(model))
    doc["sequence"] = {"structural_mode":mode,"parent_project_sha256":project.identity(doc),"origin":str(origin)}
    doc["mode"] = "COUPLED" if mode == "THERMAL_CURE_RESIDUAL" else "DEPOSITION_THERMAL"
    doc["project_id"] = doc["project_id"][:34]+"_heat"
    return doc


def plan(compiled):
    model = compiled.model
    body = thermal_tracks.plan(compiled)
    body["material_table_points"] = {str(mid):len(law.grid) if law.tabulated else 0 for mid,law in model.laws.items()}
    body["radiation"] = ({"enabled":False} if model.radiation is None else {
        "enabled":True,"emissivity":model.radiation.emissivity,"environment_K":model.radiation.environment_K,
        "maximum_HF_table_interpolation_relative_bound":model.radiation.max_relative_interpolation_bound(),
        "method":"SURF152_CONST_VIEW_FACTOR_TO_AMBIENT_EQUIVALENT_NONLINEAR_HF"})
    body["independent_reference"] = ("NONLINEAR_CENTROID_HEX8" if model.physics.variable or model.radiation
                                     else "FULL_INCREMENTAL_CSR_SPARSE_HEX8")
    return body


def build(path, output):
    from ansys_simulation_agent.apdl_platform_phase3.history import sha_file
    from ansys_simulation_agent.apdl_platform_smp.surface import save_lines

    from . import release

    path = Path(path).resolve(strict=True)
    compiled = compile_document(project.read_project(path),path.parent)
    if compiled.doc["mode"] in project.STRUCTURE_MODES:
        compiled = compile_document(thermal_stage(compiled,path),path.parent)
    model = compiled.model
    decks = stable.compiled_decks(model)
    audit = release.audit(model,decks)
    budget = release.budget(model,decks)
    out = project.output_directory(output)
    out.mkdir(exist_ok=False,parents=True)
    project.write_exclusive(out/native.MODEL,native.snapshot(model))
    project.write_exclusive(out/"PROCESS_INPUT.json",model.inputs())
    thermal = out/"thermal"
    thermal.mkdir()
    for name,commands in decks.items():
        save_lines(thermal/name,commands)
    result = plan(compiled)|{"build":str(out),"project_sha256":sha_file(path),
                              "resource_estimate":budget,"deck_audit":audit,"MAPDL_launches":0,"SOLVE_calls":0}
    project.write_exclusive(out/"PLAN.json",result)
    return result
