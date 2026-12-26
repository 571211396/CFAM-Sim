"""Workbench backend selection, bounded path builds and scientific previews."""

from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
import math
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase6 import cases, geometry, native_release
from ansys_simulation_agent.apdl_platform_phase6.paths import parse_gcode
from ansys_simulation_agent.apdl_platform_smp.surface import num, save_lines
from ansys_simulation_agent.apdl_workbench import native, project
from ansys_simulation_agent.orientation import build_mapdl_orientation_field

from . import beams, robot
from .sparse_heat import SparseHeat


ROUTES = ("AUTO", "SMALL_REFERENCE", "SPARSE_REFERENCE", "BATCH_SMP_PRODUCTION", "FROZEN_COMPATIBILITY")
SPARSE_LATTICE = 12_000
SPARSE_INTERVALS = 2_144
SPARSE_CELL_STEPS = 650_000


def axes_of(value):
    if "axes_m" in value:
        require(set(value) == {"axes_m"} and set(value["axes_m"]) == set("xyz"), "Choose complete coordinate axes")
        axes = [np.asarray(value["axes_m"][a], dtype=float) for a in "xyz"]
    else:
        xyz = np.asarray(value["dimensions_m"], dtype=float)
        cells = value["xy_divisions"]
        dz = np.asarray(value["layer_thickness_m"], dtype=float)
        require(xyz.shape == (3,) and np.isfinite(xyz).all() and (xyz > 0).all() and len(cells) == 2
                and all(type(n) is int and 1 <= n <= SPARSE_LATTICE for n in cells)
                and dz.ndim == 1 and 1 <= len(dz) <= SPARSE_LATTICE
                and np.isfinite(dz).all() and (dz > 0).all()
                and math.isclose(float(dz.sum()), xyz[2], rel_tol=1e-10), "Invalid structured lattice dimensions")
        require(math.prod([c+1 for c in cells])*(len(dz)+1) <= SPARSE_LATTICE,
                "Native production cases require a compatible verified compiler adapter")
        axes = [np.linspace(0., xyz[i], n+1) for i,n in enumerate(cells)] + [np.r_[0., np.cumsum(dz)]]
    require(all(a.ndim == 1 and a.size >= 2 and np.isfinite(a).all() and (np.diff(a) > 0).all() for a in axes),
            "Grid axes must be finite and strictly increasing")
    require(math.prod(map(len, axes)) <= SPARSE_LATTICE, "Lattice exceeds the bounded generic sparse reference")
    return axes


def motions_of(doc):
    path = doc["path"]
    if path["format"] == "events_si":
        moves = tuple(cases.declared_motion(path["events"]))
    else:
        require(path["format"] == "gcode" and re.search(r"(?im)^\s*G2[01]\b", path["text"])
                and re.search(r"(?im)^\s*G9[01]\b", path["text"]), "Explicit G-code units and coordinate mode are required")
        selected = {row["line"]:cases.track(row) for row in path["deposition_lines"]}
        require(len(selected) == len(path["deposition_lines"]), "Duplicate G-code track assignment")
        moves = parse_gcode(path["text"], selected, tool_materials={int(k):v for k,v in path["tools"].items()},
                            chord_error_m=path["chord_error_m"], power_W_per_unit=path["power_W_per_unit"])
    require(moves and all(len(m.points_m) <= 10_000 for m in moves), "Empty or unbounded path")
    return moves


def split_source_clock(process, breaks):
    if not breaks:
        return process
    split = []
    first = process.mesh.first_active_step.copy()
    pool = sorted(breaks)
    cursor = 0
    for frame in process.intervals:
        edges = [frame.left_s]
        while cursor < len(pool) and pool[cursor] < frame.right_s:
            if pool[cursor] > frame.left_s:
                edges.append(pool[cursor])
            cursor += 1
        edges.append(frame.right_s)
        first[frame.born] = len(split)+1
        for ordinal, (a,b) in enumerate(zip(edges, edges[1:])):
            require(float(b)-float(a) > 1e-12, "Beam switch is too close to a physical event to resolve")
            born = frame.born if ordinal == 0 else np.zeros_like(frame.born)
            split.append(replace(frame, index=len(split)+1, left_s=a, right_s=b, born=born))
    return replace(process, intervals=tuple(split), mesh=replace(process.mesh, first_active_step=first))


def boundaries(doc):
    raw = doc["boundaries"]
    initial, ambient, film = (raw[name] for name in ("initial_K","ambient_K","film_W_m2K"))
    require(np.isfinite([initial,ambient,film]).all() and min(initial,ambient,film) > 0,
            "Absolute temperatures and a positive film coefficient are required")
    require(set(raw) <= {"initial_K","ambient_K","film_W_m2K","release_max_K","release_max_delta_alpha","fixture"},
            "Unsupported boundary condition")
    values = raw | {"release_max_K":raw.get("release_max_K",ambient+1), "release_max_delta_alpha":raw.get("release_max_delta_alpha",.008)}
    require(values["release_max_K"] > 0 and 0 <= values["release_max_delta_alpha"] <= 1, "Invalid release criteria")
    return values


def material_families(cards, mode):
    for mid,card in cards.items():
        family = card.get("polymer_family")
        if family is not None:
            require(family in {"THERMOSET","THERMOPLASTIC","NON_POLYMER","OTHER"}, f"Invalid polymer family for material {mid}")
        if mode in project.CURE_MODES and family in {"THERMOPLASTIC","NON_POLYMER"}:
            require(not card.get("cure",{}).get("reactive",False),
                    f"Material {mid} cannot use the thermoset reaction law. Declare it inert or choose a thermal mode")


class Compiled(native.WorkbenchModel):
    """Reuse the existing APDL, material and POST conventions with a sparse reference."""

    def __init__(self, doc, directory, process, cards, settings, thermal, route):
        self.doc, self.directory, self.process, self.settings, self.cards, self.thermal = doc, directory, process, settings, cards, thermal
        self.definition = process.mesh
        self.steps = len(process.intervals)
        self.mesh = SimpleNamespace(node_count=len(self.definition.node_ids))
        self.conn = self.definition.connectivity+1
        self.resources, self.backend = native.resources(doc.get("resources", {}))
        marks = doc["solver"].get("checkpoint_steps")
        if marks is None:
            marks = sorted({1, min(2,self.steps), min(3,self.steps), self.steps, *range(64,self.steps+1,64)})
        require(isinstance(marks,list) and marks and marks == sorted(set(marks)) and marks[0] == 1 and marks[-1] == self.steps
                and all(type(i) is int and 1 <= i <= self.steps for i in marks), "Invalid checkpoint cadence or final endpoint")
        self.checkpoints = tuple(marks)
        self.orientation = build_mapdl_orientation_field(self.definition.axes)
        self.face_material = max(cards)+1
        self.initial = float(settings["ambient_K"])
        self.start_temperature = float(settings["initial_K"])
        self.thermal_ranges = {}
        for mid,card in cards.items():
            lohi = card["thermal"].get("valid_T_K")
            require(lohi is not None or card["classification"] == "SYNTHETIC_BENCHMARK", "Real materials require a valid temperature range")
            if lohi is not None:
                require(len(lohi) == 2 and np.isfinite(lohi).all() and 0 < lohi[0] < lohi[1], "Invalid thermal evidence limits")
                self.thermal_ranges[mid] = tuple(lohi)
        heat = SparseHeat if route == "SPARSE_REFERENCE" else native.native_model.DiscreteHeat
        self.physics = heat(self.definition, thermal, self.initial, settings["film_W_m2K"])


def compile_document(original, directory, backend=None):
    doc = deepcopy(original)
    robot.verify_provenance(doc)
    geometry_only = bool(doc.get("geometry_review", {}).get("unresolved"))
    route = backend or doc.get("backend","AUTO")
    require(route in ROUTES[:3], "Select a supported generic backend or open a verified production project")
    require("archive" not in doc and doc["mode"] in project.MODES
            and doc["case_class"] in {"validation","calibration","prediction"}, "Use an editable SI model")
    grid = axes_of(doc["geometry"])
    system = doc.get("laser_system")
    heads = beams.bind(doc, geometry_only=geometry_only) if system is not None else {}
    cards = {} if geometry_only else project.material_cards(doc,directory)
    material_families(cards,doc["mode"])
    moves = motions_of(doc)
    max_dt = Fraction(str(doc["solver"]["max_step_s"]))
    require(max_dt > 0, "Use a positive physical increment")
    lower = sum(math.ceil((m.right_s-m.left_s)/max_dt) for m in moves)
    cells = math.prod(len(a)-1 for a in grid)
    require(0 < lower <= SPARSE_INTERVALS and cells*max(1,lower+sum(m.track is not None for m in moves))
            <= SPARSE_CELL_STEPS, "Generic geometry/clock exceeds its bounded offline work budget")
    require(doc["mode"] not in {"TRANSIENT_THERMAL","STEADY_THERMAL"} or not any(m.track for m in moves),
            "Deposition requires a changing-activity analysis mode")
    require(not geometry_only or doc["mode"] == "DEPOSITION_THERMAL", "Geometry review has no material solver state")
    if system is not None:
        require(not any(m.laser_W for m in moves), "Independent beams require zero legacy event power")
        events = doc["path"].get("events", [{} for _ in moves])
        spec, edges, nozzle = beams.prepare(system, grid, moves, events, unit_response=geometry_only)
    else:
        edges = set()
    laser = doc["laser"]
    require(laser["power_basis"] == "effective_W" and laser.get("source"), "Document the legacy laser-power basis")
    require(not geometry_only or all(m.laser_W == 0 for m in moves), "Geometry review has no physical heat input")
    if not geometry_only and system is None and route != "SPARSE_REFERENCE" and math.prod(map(len,grid)) <= 1024 and lower <= 512:
        try:
            model = native.WorkbenchModel(doc,directory)
        except ValueError as exc:
            if route != "AUTO" or str(exc) != "The birth/event clock requires 1–512 solved increments":
                raise
        else:
            return model.process, model, "SMALL_REFERENCE", {}, "COMPLETE_DENSE_REFERENCE"
    require(doc["mode"] != "STEADY_THERMAL",
            "The sparse and multiple-beam compilers are transient. Use the existing steady thermal route")
    existing = tuple(geometry.Existing(cases.track(r),tuple(r["xy_bounds_m"])) for r in doc["existing"])
    process = project.compact(geometry.compile_process(grid,existing,moves,max_step=max_dt,
        beam_radius_m=laser["radius_m"],cutoff_sigma=laser["cutoff_sigma"],overlap_policy=doc["overlap_policy"]))
    process = split_source_clock(process,edges)
    count = len(process.intervals)
    require(count <= SPARSE_INTERVALS and len(process.cells)*count <= SPARSE_CELL_STEPS,
            "Actual birth subdivisions exceed the bounded generic compilation budget")
    if system is not None:
        process, totals = beams.map_loads(process,grid,spec,nozzle,unit_response=geometry_only)
    else:
        totals = {}
    dense_eligible = math.prod(map(len,grid)) <= 1024 and count <= 512
    if route == "SMALL_REFERENCE":
        require(dense_eligible, "This actual grid or event clock exceeds the dense-reference limits")
    if route == "AUTO":
        route = "SMALL_REFERENCE" if dense_eligible else "SPARSE_REFERENCE"
    if geometry_only:
        return process, None, route, totals, "GEOMETRY_ONLY_PENDING_MATERIAL_AND_PROCESS"
    used = set(map(int,process.mesh.material_ids))
    require(used <= cards.keys(), "An occupied material ID has no matching scientific material card")
    cards = {mid:cards[mid] for mid in sorted(used)}
    if doc["case_class"] == "prediction":
        require(all(r["classification"] != "SYNTHETIC_BENCHMARK" for r in cards.values()) and doc.get("baseline_evidence"),
                "Predictions require scientific material cards and verified baseline evidence")
        for pin in doc["baseline_evidence"]:
            verified_sha((directory/pin["path"]).resolve(strict=True),pin["sha256"])
    thermal = {mid:project.thermal_properties(card["thermal"]) for mid,card in cards.items()}
    for h in heads.values():
        mid = h["material"]
        require(mid in cards and h["deposition_temperature_K"] == thermal[mid].birth_K,
                "Each participating head needs its material's matching birth temperature")
    for mid,card in cards.items():
        if doc["mode"] in project.CURE_MODES:
            project.material_cure(card,directory,feedback=doc["mode"] != "THERMAL_CURE",purpose=doc["case_class"])
        if doc["mode"] in project.STRUCTURE_MODES:
            require(bool(card.get("mechanical")), f"{mid} is missing its structural material card")
    model = Compiled(doc,directory,process,cards,boundaries(doc),thermal,route)
    return process, model, route, totals, "OFFLINE_EXPOSED_FACE_HEX8_REFERENCE"


def plan(doc, compiled):
    process, model, route, loads, status = compiled
    mesh = process.mesh
    n, e = len(mesh.node_ids), len(mesh.element_ids)
    settings = doc["solver"]
    motions = process.motions
    return {"project_id":doc["project_id"], "mode":doc["mode"],"backend":route,"status":status, "native_starts":0,
            "nodes":n,"elements":e,"physical_steps":len(process.intervals),"final_time_exact_s":str(process.intervals[-1].right_s),
            "initially_active":int(np.count_nonzero(mesh.first_active_step==0)),"birth_events":sum(f.born.any().item() for f in process.intervals),
            "materials":{str(x):int(np.count_nonzero(mesh.material_ids==x)) for x in sorted(set(mesh.material_ids))},
            "moves":{k:sum(m.kind==k for m in motions) for k in sorted({m.kind for m in motions})},
            "min_increment_s":float(min(f.right_s-f.left_s for f in process.intervals)), "mesh_sha256":mesh.fingerprint(),
            "max_increment_requested_s":settings["max_step_s"],"checkpoints":list(model.checkpoints) if model else [],
            "native_resource_request":model.resources if model else None,"threads":model.backend["threads"] if model else None,
            "offline_memory_terms_bytes":{"mesh_arrays":sum(a.nbytes for a in
                (mesh.node_xyz_m,mesh.connectivity,mesh.axes,mesh.first_active_step,mesh.volume_m3)),
                "dense_matrix":8*n*n if route == "SMALL_REFERENCE" and model else None,
                "sparse_COOs_before_fill":24*64*e if route == "SPARSE_REFERENCE" and model else None},
            "capacity_note":"Array components exclude Python face objects and sparse-factor fill-in. No generic native time estimate.",
            "source_integrals":loads,"source_integral_unit":"s per unit W response" if model is None else "J",
            "readiness_limits":doc.get("geometry_review",{}).get("unresolved",[]),
            "scientific_strategy":["exact event clock; independent exposed-face power and element volume",
                                   "lumped Cp and film; Gauss8 conduction; ESTIF; backward Euler"] if model else
                                   ["geometry, material occupancy, nominal tangent and unit-power surface partition"]}


def geometry_lines(mesh):
    yield from ("/PREP7","/UNITS,SI","ET,1,278","TYPE,1","! Geometry review only: no scientific material temperatures or solve")
    orientations = build_mapdl_orientation_field(mesh.axes)
    yield from orientations.commands
    for node,xyz in zip(mesh.node_ids,mesh.node_xyz_m,strict=True):
        yield "N,"+str(node)+","+",".join(map(num,xyz))
    for eid,node_ids,mat,axis in zip(mesh.element_ids,mesh.connectivity+1,mesh.material_ids,orientations.coordinate_ids,strict=True):
        yield f"MAT,{mat}"
        yield f"ESYS,{axis}"
        yield f"EN,{eid},"+",".join(map(str,node_ids))
    yield "FINISH"


def build(path, output, *, backend=None, compiled=None, expected_project=None):
    path = Path(path).resolve(strict=True)
    digest = sha_file(path)
    doc = project.read_project(path)
    require(expected_project is None or project.identity(doc) == expected_project,
            "Project changed between validation and compilation")
    compiled = compiled if compiled is not None else compile_document(doc,path.parent,backend)
    verified_sha(path,digest)
    process, model, _, _, _ = compiled
    summary = plan(doc,compiled)
    out = project.output_directory(output)
    out.mkdir(parents=True,exist_ok=False)
    mesh = process.mesh
    np.savez_compressed(out/"MESH.npz",node_ids=mesh.node_ids,node_xyz_m=mesh.node_xyz_m,element_ids=mesh.element_ids,
                       connectivity=mesh.connectivity,material_ids=mesh.material_ids,axes=mesh.axes,
                       volume_m3=mesh.volume_m3,first_active_step=mesh.first_active_step,regions=mesh.regions)
    frames = [{"step":f.index,"left_s":str(f.left_s),"right_s":str(f.right_s),"motion":f.motion+1,
               "born":mesh.element_ids[f.born].tolist(),"active":int(np.count_nonzero(f.active)),
               "exposed_area_m2":math.fsum(face.area_m2 for face in f.convection_faces),
               "source_sample_s":f.source_audit.get("sample_s",str((f.left_s+f.right_s)/2)),
               "nozzle_at_load_sample_m":f.source_audit.get("nozzle_m"),"heading_xy":f.source_audit.get("heading_xy"),
               "birth_applied_at_s":f.source_audit.get("birth_applied_at_s",str(f.left_s)),
               "evidence":f.source_audit.get("evidence"),"beams":f.source_audit.get("sources",[]),
               "heat_flux_W_m2":sorted((e,side,value) for (e,side),value in f.heat.items())} for f in process.intervals]
    project.write_exclusive(out/"PROCESS_EVENTS.json",{"events":[{"index":i+1,"kind":m.kind,"points_m":m.points_m,
        "left_s":str(m.left_s),"right_s":str(m.right_s)} for i,m in enumerate(process.motions)],"clock":frames})
    if model is None:
        save_lines(out/"geometry.inp", geometry_lines(mesh))
    else:
        # Deck generation and native publication remain distinct artifact types.
        tree = out/"apdl"
        tree.mkdir()
        for name,lines in native_release.thermal_decks(model).items():
            save_lines(tree/name,lines)
    summary.update(project_sha256=digest, outputs={p.relative_to(out).as_posix():sha_file(p)
                   for p in sorted(out.rglob("*")) if p.is_file()})
    project.write_exclusive(out/"PLAN.json",summary)
    return summary
