"""Compile substrate deposition for the existing guarded Batch-SMP kernel."""

from copy import deepcopy
from dataclasses import dataclass
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase4.engine import ThermalTrial
from ansys_simulation_agent.apdl_platform_phase6.native_model import SURVIVAL
from ansys_simulation_agent.apdl_platform_phase6 import native_release
from ansys_simulation_agent.apdl_platform_smp.surface import num, save_lines
from ansys_simulation_agent.apdl_workbench import native, project
from ansys_simulation_agent.apdl_workbench_v12 import model as previous
from ansys_simulation_agent.apdl_workbench_v12.sparse_heat import SparseHeat
from ansys_simulation_agent.orientation import build_mapdl_orientation_field

from . import mesh, recipe


CONTACT = "CONFORMING_SHARED_NODES_PERFECT_THERMAL_CONTACT"


class ThermalReference(SparseHeat):
    """Use the existing sparse conduction and capacity with per-face convection."""

    def __init__(self, mesh, materials, ambient, film, layout):
        super().__init__(mesh, materials, ambient, film)
        self.bottom = layout.bottom
        self.z0 = layout.origin[2]

    def film_for(self, face):
        if face.normal[2] < -0.5 and abs(face.centroid_m[2]-self.z0) <= recipe.TOL:
            if self.bottom["type"] == "ADIABATIC":
                return 0., self.ambient
            if self.bottom["type"] == "CONVECTION":
                return self.bottom["film_W_m2K"], self.bottom["ambient_K"]
        return self.film, self.ambient

    def prepare(self, frame, before, seed):
        dt = float(frame.right_s-frame.left_s)
        C = self.lump(frame.active)
        old = self.lump(frame.active & ~frame.born)
        film, bath, surface = (np.zeros_like(C) for _ in range(3))
        powers = []
        for face in frame.convection_faces:
            ids = np.asarray(face.node_ids)-1
            h, ambient = self.film_for(face)
            hA = h*face.area_m2/4
            film[ids] += hA
            bath[ids] += hA*(ambient-self.ambient)
            power = face.area_m2*frame.heat.get((face.element_id,face.face_number),0.)
            powers.append(power)
            surface[ids] += power/4
        laser = math.fsum(powers)
        require(math.isclose(laser, frame.source_audit["P_FE_applied_total_W"], rel_tol=1e-12, abs_tol=1e-12),
                "逐束光斑积分与节点载荷不一致")
        coefficients = self.ke * (dt*np.where(frame.active,1.,SURVIVAL))[:,None,None]
        matrix = coo_matrix((coefficients.ravel(),(self.rows,self.cols)),shape=(len(C),len(C))).tocsc()
        factor = splu(matrix+diags(C+dt*film,format="csc"))
        rhs = C*(seed-self.ambient)+dt*(surface+bath)
        prior = float(old@(before-self.ambient))
        birth = float((C-old)@(seed-self.ambient))

        def solve(hgen):
            rates = np.zeros_like(C)
            hgen = np.asarray(hgen)
            require(hgen.shape == frame.active.shape and np.isfinite(hgen).all()
                    and (hgen>=0).all() and not hgen[~frame.active].any(), "活动域及体积发热不一致")
            np.add.at(rates,self.mesh.connectivity.ravel(),np.repeat(hgen*self.mesh.volume_m3/8,8))
            rise = factor.solve(rhs+dt*rates)
            film_loss = dt*float(film@rise-bath.sum())
            return ThermalTrial(frame.index,frame.right_s,self.ambient+rise,hgen,self.mesh.volume_m3,
                                laser*dt,birth,film_loss,float(C@rise)-prior,"INDEPENDENT_SPARSE_SUBSTRATE_HEX8")

        return solve


class Model(native.WorkbenchModel):
    resource_options = staticmethod(native.resources)
    reference_heat = ThermalReference

    def __init__(self, doc, directory, layout, process, cards, thermal):
        self.doc, self.directory, self.layout = doc, directory, layout
        self.process, self.cards, self.thermal = process, cards, thermal
        self.definition = process.mesh
        self.steps = len(process.intervals)
        self.settings = previous.boundaries(doc)
        self.initial = float(self.settings["ambient_K"])
        self.start_temperature = layout.initial
        self.resources, self.backend = self.resource_options(doc.get("resources",{}))
        self.mesh = SimpleNamespace(node_count=len(self.definition.node_ids))
        self.conn = self.definition.connectivity+1
        require(np.array_equal(np.unique(self.conn), self.definition.node_ids), "网格含无拓扑节点")
        self.face_material = max(cards)+1
        self.orientation = build_mapdl_orientation_field(self.definition.axes)
        marks = doc["solver"].get("checkpoint_steps")
        mandatory = {1,min(2,self.steps),min(3,self.steps),self.steps}
        if marks is None:
            marks = sorted(mandatory | set(range(64,self.steps+1,64)))
        require(isinstance(marks,list) and all(type(i) is int and 1<=i<=self.steps for i in marks)
                and marks == sorted(set(marks)) and mandatory <= set(marks),
                "检查点须包含最初三步和末步，步号须唯一且按升序排列")
        self.checkpoints = tuple(marks)
        self.thermal_ranges = {}
        for mid,card in cards.items():
            bounds = card["thermal"].get("valid_T_K")
            require(bounds is not None or card["classification"]=="SYNTHETIC_BENCHMARK", f"材料 {mid} 缺少有效温区")
            if bounds is not None:
                require(len(bounds)==2 and np.isfinite(bounds).all() and 0<bounds[0]<bounds[1], f"材料 {mid} 温区无效")
                self.thermal_ranges[mid]=tuple(bounds)
        self.physics = self.reference_heat(self.definition,thermal,self.initial,self.settings["film_W_m2K"],layout)
        initial_nodes = self.definition.first_active_step==0
        self.require_temperature_domain(np.full(self.mesh.node_count,self.start_temperature),initial_nodes)
        for mid,(low,high) in self.thermal_ranges.items():
            if np.any((self.definition.material_ids==mid) & ~initial_nodes):
                require(low <= thermal[mid].birth_K <= high, f"材料 {mid} 出生温度超出有效温区")

    def inputs(self):
        data = super().inputs()
        data["process"]["classification"] = {str(mid):c["classification"] for mid,c in self.cards.items()}
        return data | {"substrate_print":self.doc[recipe.KEY],"thermal_interface":CONTACT}

    def surface_ambient(self, face):
        return self.physics.film_for(face)[1]

    def solid_deck(self):
        # Preserve the exact signed mesh at the text-to-binary64 boundary.
        coordinates = iter(zip(self.definition.node_ids,self.definition.node_xyz_m,strict=True))
        for line in super().solid_deck():
            if line.startswith("N,"):
                nid, point = next(coordinates)
                line = f"N,{nid},"+",".join(f"{x:.17g}" for x in point)
            yield line

    def surfaces(self, frame):
        film = [(2,face,self.physics.film_for(face)[0]) for face in frame.convection_faces]
        laser = [(3,face,frame.heat.get((face.element_id,face.face_number),0.)) for face in frame.convection_faces]
        return [(eid,kind,face,value) for eid,(kind,face,value) in enumerate(
            (item for item in (*film,*laser) if item[2]>0),start=len(self.conn)+1)]

    def surface_deck(self, frame):
        yield from ("ET,2,152","KEYOPT,2,4,1","KEYOPT,2,5,0","KEYOPT,2,8,2","KEYOPT,2,13,1",
                    "ET,3,152","KEYOPT,3,4,1","KEYOPT,3,5,0","KEYOPT,3,8,1",
                    f"MP,DENS,{self.face_material},0",f"MAT,{self.face_material}","R,2","REAL,2")
        for eid,kind,face,value in self.surfaces(frame):
            yield f"TYPE,{kind}"
            yield f"EN,{eid},"+",".join(map(str,face.node_ids))
            if kind == 2:
                yield f"SFE,{eid},1,CONV,0,{num(value)}"
                yield f"SFE,{eid},1,CONV,2,{num(self.surface_ambient(face))}"
            else:
                yield f"SFE,{eid},1,HFLUX,0,{num(value)}"
        yield "ALLSEL,ALL"

    def rows(self):
        rows = super().rows()
        for row,frame in zip(rows,self.process.intervals,strict=True):
            row["face_count"] = len(self.surfaces(frame))
        return rows


@dataclass(frozen=True)
class Compiled:
    doc: dict
    layout: recipe.Layout
    process: object
    model: Model
    laser_totals: dict


def compile_document(original, directory):
    doc = deepcopy(original)
    require(doc["mode"] in {"DEPOSITION_THERMAL", "THERMAL_CURE", "COUPLED", "THERMAL_STRESS", "THERMAL_CURE_RESIDUAL"}
            and doc["case_class"] in {"validation", "calibration", "prediction"}, "请选择包含沉积活动域的物理模式和用途")
    layout = recipe.resolve(doc)
    doc["boundaries"]["initial_K"] = layout.initial
    process,heads,loads = mesh.compile_process(layout,doc)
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
    thermal = {i:project.thermal_properties(c["thermal"]) for i,c in cards.items()}
    for head in heads.values():
        mid = head["material"]
        require(mid in thermal and head["deposition_temperature_K"]==thermal[mid].birth_K,
                "所用打印头需绑定参加沉积的材料及对应出生温度")
    for mid,card in cards.items():
        if doc["mode"] in project.CURE_MODES:
            project.material_cure(card,directory,feedback=doc["mode"]!="THERMAL_CURE",purpose=doc["case_class"])
        if doc["mode"] in project.STRUCTURE_MODES:
            require(card.get("mechanical"),f"材料 {mid} 缺少力学卡")
    m = Model(doc,directory,layout,process,cards,thermal)
    return Compiled(doc,layout,process,m,loads)


def plan(compiled):
    doc, layout, process, m, source = (compiled.doc,compiled.layout,compiled.process,compiled.model,compiled.laser_totals)
    field = process.mesh
    subs = field.regions == "substrate"
    prebuilt = (field.first_active_step == 0) & ~subs
    volume = field.volume_m3
    tracks = []
    for order,track in enumerate(layout.tracks,1):
        idx = np.array([c.track.layer==track.layer and c.track.name==track.name for c in process.cells])
        tracks.append({"layer":track.layer,"track":track.number,"placement_order":order,
                       "start_m":track.start,"end_m":track.end,"material":track.material,
                       "speed_m_s":track.speed,"fiber_deg":track.fiber_angle,"prebuilt":track.prebuilt,
                       "elements":int(idx.sum()),"voxelized_volume_m3":float(volume[idx].sum()),
                       "nominal_strip_volume_m3": math.dist(track.start,track.end)*track.width*layout.heights[track.layer-1]})
    return native.summary(m) | {
        "status":"OFFLINE_SUBSTRATE_PROCESS_COMPILED","construction":"SUBSTRATE_TRACKS",
        "physical_print_layers":len(layout.heights),"tracks_per_layer":[layer["tracks"] for layer in doc[recipe.KEY]["layers"]],
        "substrate_elements":int(subs.sum()),"substrate_volume_m3":float(volume[subs].sum()),
        "prebuilt_print_elements":int(prebuilt.sum()),"independent_reference":"FULL_SPARSE_HEX8",
        "thermal_contact":CONTACT,"structural_connection_if_transferred":"SHARED_TOPOLOGY_PERFECT_BOND",
        "bottom":layout.bottom,"tracks":tracks,"laser_energy_by_beam_J":source,
        "native_release_eligible_mode":doc["mode"]=="DEPOSITION_THERMAL","new_MAPDL_starts":0,
    }


def build(path, output):
    path = Path(path).resolve(strict=True)
    compiled = compile_document(project.read_project(path),path.parent)
    out = project.output_directory(output)
    out.mkdir(parents=True,exist_ok=False)
    project.write_exclusive(out/native.MODEL,native.snapshot(compiled.model))
    project.write_exclusive(out/"PROCESS_INPUT.json",compiled.model.inputs())
    target = out/"thermal"
    target.mkdir()
    for name,lines in native_release.thermal_decks(compiled.model).items():
        save_lines(target/name,lines)
    body = plan(compiled) | {"project_sha256":sha_file(path),"build":str(out)}
    project.write_exclusive(out/"PLAN.json",body)
    return body
