"""Versioned SI projects, material validation and the common path compiler."""

from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
import csv
import io
import json
import math
import os
from pathlib import Path
import re
from uuid import uuid4

import numpy as np

from ansys_simulation_agent.apdl_platform.paths import PROJECT
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase3.material import CLASSIFICATIONS, load_law, present
from ansys_simulation_agent.apdl_platform_phase6.cases import declared_motion, track
from ansys_simulation_agent.apdl_platform_phase6.geometry import Existing, compile_process
from ansys_simulation_agent.apdl_platform_phase6.paths import parse_gcode
from ansys_simulation_agent.apdl_platform_phase6.thermal import ThermalMaterial
from ansys_simulation_agent.cure.reaction_heat import ReactionHeatBasis, ReactionHeatModel


SCHEMA = "APDL_RESEARCH_PROJECT_V1"
MODES = {
    "STEADY_THERMAL": "稳态热分析",
    "TRANSIENT_THERMAL": "瞬态热分析",
    "DEPOSITION_THERMAL": "沉积与移动热源",
    "THERMAL_CURE": "单向热–固化",
    "COUPLED": "显式热–固化反馈",
    "THERMAL_STRESS": "顺序热应力",
    "THERMAL_CURE_RESIDUAL": "热–固化–结构及释放",
}
CURE_MODES = {"THERMAL_CURE", "COUPLED", "THERMAL_CURE_RESIDUAL"}
STRUCTURE_MODES = {"THERMAL_STRESS", "THERMAL_CURE_RESIDUAL"}
TEMPLATE = PROJECT / "workbench" / "projects" / "synthetic_template.apdl.json"
GIB = 1024**3
DEFAULT_RESOURCES = {"wall_seconds": 900, "working_GiB": 2, "rss_GiB": 3, "threads": 1}


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True)+"\n").encode("utf-8")


def identity(value):
    return sha256(encoded(value)).hexdigest().upper()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),
                      parse_constant=lambda token: (_ for _ in ()).throw(ValueError(f"Invalid JSON number {token}")))


def write_exclusive(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(encoded(value))


def output_directory(path):
    target = Path(path).resolve()
    from ..portable import WORK
    allowed = WORK / "workbench"
    require(target.is_relative_to(allowed) and target.drive.upper() == __import__("ansys_simulation_agent.portable",fromlist=["DRIVE"]).DRIVE,
            f"Use a user data directory under {allowed} on the workspace volume")
    require(not target.is_relative_to(allowed / "projects"), "Save user work outside the distributed templates")
    return target


def project_id(value):
    require(isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_]{2,39}", value),
            "Project ID must have 3–40 lowercase ASCII letters, digits or underscores")
    return value


def read_project(path):
    doc = load_json(path)
    require(isinstance(doc, dict) and doc.get("schema") == SCHEMA and doc.get("units") == "SI",
            "Not an SI APDL Workbench project")
    project_id(doc.get("project_id"))
    return doc


def save_project(path, doc):
    target = output_directory(path)
    require(doc.get("units") == "SI" and doc.get("schema") == SCHEMA, "Save requires an SI project")
    project_id(doc.get("project_id"))
    if not target.exists():
        write_exclusive(target, doc)
        return target
    old = target.read_bytes()
    old_doc = read_project(target)
    require(old_doc["project_id"] == doc["project_id"], "Use Copy to change the project identity")
    raw = encoded(doc)
    if old == raw:
        return target
    revision = target.parent / (target.name + ".versions") / (sha256(old).hexdigest() + ".json")
    revision.parent.mkdir(exist_ok=True)
    if not revision.exists():
        with revision.open("xb") as stream:
            stream.write(old)
    temporary = target.with_name(f".{target.name}.{uuid4().hex}.new")
    try:
        with temporary.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        require(target.read_bytes() == old, "Project changed in another editor. Reload before saving")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def make_project(identifier, title=None, *, template=TEMPLATE):
    doc = deepcopy(read_project(template))
    require("archive" not in doc, "Use an editable template for a new simulation")
    doc.update(project_id=project_id(identifier), title=title or identifier, results=[])
    return doc


def copy_project(doc, identifier):
    clone = deepcopy(doc)
    clone.update(project_id=project_id(identifier), title=f"{doc['title']} 副本", results=[])
    return clone


def si(value, unit):
    value = float(value)
    factors = {"m": 1., "mm": .001, "um": 1e-6, "s": 1., "K": 1.,
               "C": 1., "m/s": 1., "mm/min": 1/60000, "W": 1.,
               "Pa": 1., "MPa": 1e6, "GPa": 1e9, "deg": 1.}
    require(unit in factors and math.isfinite(value), f"Invalid value or unit: {unit}")
    return value * factors[unit] + (273.15 if unit == "C" else 0.)


def axes_of(geometry):
    if "axes_m" in geometry:
        require(set(geometry) == {"axes_m"}, "Choose coordinate axes or dimensions and subdivisions")
        axes = [np.asarray(geometry["axes_m"][axis], dtype=float) for axis in "xyz"]
    else:
        size = np.asarray(geometry["dimensions_m"], dtype=float)
        n = geometry["xy_divisions"]
        layers = np.asarray(geometry["layer_thickness_m"], dtype=float)
        require(size.shape == (3,) and len(n) == 2 and all(type(i) is int and i > 0 for i in n)
                and layers.ndim == 1 and layers.size > 0 and (layers > 0).all() and (size > 0).all()
                and math.isclose(layers.sum(), size[2], rel_tol=1e-10), "Geometry, subdivisions or layer heights disagree")
        require((n[0]+1)*(n[1]+1)*(len(layers)+1) <= 1024, "V1.0 independent reference supports at most 1024 lattice nodes")
        axes = [np.linspace(0., size[i], n[i]+1) for i in range(2)] + [np.r_[0., np.cumsum(layers)]]
    require(all(a.ndim == 1 and 2 <= len(a) <= 1024 and np.isfinite(a).all()
                and (np.diff(a) > 0).all() for a in axes), "The three structured axes must be finite and strictly increasing")
    require(math.prod(map(len, axes)) <= 1024, "V1.0 independent reference supports at most 1024 lattice nodes")
    return axes


def import_points(raw, *, delimiter, length_unit, speed_unit, coordinates, start_m=(0., 0., 0.)):
    """One target point per row. A row describes the segment ending at that point."""
    require(coordinates in {"absolute", "relative"} and length_unit in {"m", "mm", "um"}
            and speed_unit in {"m/s", "mm/min"}, "Declare global XYZ, source length/speed units and coordinates")
    require(delimiter in {",", "\t"}, "Choose CSV comma or TXT tab")
    stream = csv.DictReader(io.StringIO(raw), delimiter=delimiter)
    fields = ("kind", "x", "y", "z", "speed", "laser_W", "duration_s", "layer", "track", "material", "width", "fiber_deg")
    require(stream.fieldnames is not None and len(set(stream.fieldnames)) == len(fields)
            and set(stream.fieldnames) == set(fields), "Expected route columns: " + ", ".join(fields))
    previous = tuple(map(float, start_m))
    rows = []
    for line, row in enumerate(stream, 2):
        try:
            require(None not in row and all(v is not None for v in row.values()), "Incomplete route row")
            kind = row["kind"].strip().lower()
            p = tuple(si(row[a], length_unit) for a in "xyz")
            target = tuple(a+b for a, b in zip(previous, p, strict=True)) if coordinates == "relative" else p
            segment = {"kind":kind, "laser_W":si(row["laser_W"] or 0, "W")}
            if kind in {"deposit", "travel"}:
                segment.update(points_m=[list(previous), list(target)], speed_m_s=si(row["speed"], speed_unit))
                require(not row["duration_s"], "Moving rows use speed; stationary rows use duration")
            else:
                require(kind in {"dwell", "cool", "release", "extruder"}, f"Unsupported operation {kind}")
                require(target == previous and not row["speed"], "Stationary rows must stay at the previous waypoint")
                segment.update(points_m=[list(previous)], duration_s=row["duration_s"] or "0")
            if kind == "deposit":
                segment.update(layer=int(row["layer"]), track=row["track"], material=int(row["material"]),
                               width_m=si(row["width"], length_unit),
                               fiber_angle_deg=si(row["fiber_deg"], "deg") if row["fiber_deg"] else None)
            else:
                require(not any(row[key] for key in ("layer", "track", "material", "width", "fiber_deg")),
                        "Non-deposition row contains a track assignment")
            rows.append(segment)
            previous = target
        except (ValueError, TypeError) as error:
            raise ValueError(f"Route row {line}: {error}") from error
    require(bool(rows), "The route file has no events")
    tuple(declared_motion(rows))
    return rows


def material_cards(doc, directory):
    cards = {}
    for row in doc["materials"]:
        if "file" in row:
            require(set(row) == {"id", "file", "sha256"}, "An external card requires ID, file and SHA-256")
            p = (directory / row["file"]).resolve(strict=True)
            require(p.drive.upper() == __import__("ansys_simulation_agent.portable",fromlist=["DRIVE"]).DRIVE, "Keep material files on the workspace volume")
            verified_sha(p, row["sha256"])
            payload = load_json(p)
            require(payload.get("units") == "SI", "The external material card must explicitly use SI")
            row = payload | {"id": row["id"]}
        mid = row["id"]
        require(type(mid) is int and 1 <= mid <= 999 and mid not in cards, "Duplicate or invalid material number")
        present(row["name"], f"material {mid} name")
        require(row.get("classification") in CLASSIFICATIONS, f"Material {mid} evidence classification is required")
        present(row["source"], f"material {mid} source")
        cards[mid] = row
    return cards


def thermal_properties(raw):
    k = raw["conductivity_W_mK"]
    require(raw.get("optical", {}) is not None, "Invalid optical provenance")
    require(not raw.get("temperature_table"), "Temperature tables are editable in V1.0. The small native release requires constant thermal properties")
    if isinstance(k, (int, float)):
        k = [k]*3
    return ThermalMaterial(raw["density_kg_m3"], raw["heat_capacity_J_kgK"], tuple(k), raw["birth_K"])


def material_cure(card, root, *, feedback, purpose):
    raw = card.get("cure")
    require(isinstance(raw, dict) and type(raw.get("reactive")) is bool,
            f"{card['name']}: declare a kinetic model or explicitly mark the material inert")
    if not raw["reactive"]:
        return None, None
    if purpose != "validation":
        require(card["classification"] != "SYNTHETIC_BENCHMARK", "Synthetic kinetics cannot fill a real material gap")
    model = load_law(raw["law"], root, card["classification"])
    for name in ("existing_alpha", "deposited_alpha"):
        value = raw[name]
        require(type(value) in (float, int) and model.alpha_range[0] <= value <= model.alpha_range[1],
                f"{card['name']}: {name} is outside the kinetic evidence range")
    if not feedback and "reaction_enthalpy_J_kg" not in raw:
        return model, None
    value = raw["reaction_enthalpy_J_kg"]
    basis = ReactionHeatBasis(raw["enthalpy_basis"])
    fraction = raw.get("resin_mass_fraction")
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
            f"{card['name']}: invalid reaction enthalpy")
    require((basis == ReactionHeatBasis.PER_MASS_OF_RESIN and type(fraction) in (int, float) and 0 < fraction <= 1)
            or (basis == ReactionHeatBasis.PER_MASS_OF_COMPOSITE and fraction is None),
            f"{card['name']}: mass basis and resin fraction disagree")
    if value == 0:
        require(card["classification"] == "SYNTHETIC_BENCHMARK", "Only an explicit synthetic benchmark may use zero reaction enthalpy")
        return model, None
    heat = ReactionHeatModel(value, basis, fraction)
    heat.validate()
    return model, heat


def compact(process):
    mesh = process.mesh
    used = np.unique(mesh.connectivity)
    if len(used) == len(mesh.node_ids):
        return process
    lookup = np.full(len(mesh.node_ids), -1, dtype=int)
    lookup[used] = np.arange(len(used))
    packed = replace(mesh, node_ids=np.arange(1, len(used)+1), node_xyz_m=mesh.node_xyz_m[used],
                     connectivity=lookup[mesh.connectivity])
    frames = []
    for frame in process.intervals:
        faces = [replace(f, node_ids=tuple(int(lookup[i-1]+1) for i in f.node_ids)) for f in frame.convection_faces]
        require(all(min(f.node_ids) > 0 for f in faces), "An exposed face lost part of its topology")
        frames.append(replace(frame, convection_faces=tuple(faces)))
    return replace(process, mesh=packed, intervals=tuple(frames))


def process_of(doc, directory):
    mode, purpose = doc["mode"], doc["case_class"]
    require(mode in MODES and purpose in {"validation", "calibration", "prediction"}, "Invalid mode or scientific case class")
    require("archive" not in doc, "An imported scientific archive is read-only. Create an editable project for a new run")
    present(doc["title"], "project title")
    axes = axes_of(doc["geometry"])
    path = doc["path"]
    if path["format"] == "events_si":
        moves = tuple(declared_motion(path["events"]))
    elif path["format"] == "gcode":
        require(re.search(r"(?im)^\s*G2[01]\b", path["text"]) and re.search(r"(?im)^\s*G9[01]\b", path["text"]),
                "G-code must explicitly declare G20/G21 and G90/G91")
        marked = {row["line"]:track(row) for row in path["deposition_lines"]}
        require(len(marked) == len(path["deposition_lines"]), "Duplicate G-code deposition assignment")
        moves = parse_gcode(path["text"], marked, tool_materials={int(k):v for k,v in path["tools"].items()},
                            chord_error_m=path["chord_error_m"], power_W_per_unit=path["power_W_per_unit"])
    else:
        raise ValueError("Choose SI process events or supported explicit G-code")
    require(moves and all(len(m.points_m) <= 10000 for m in moves), "Empty or unbounded path")
    if mode in {"TRANSIENT_THERMAL", "STEADY_THERMAL"}:
        require(not any(m.kind == "deposit" for m in moves), "Choose the deposition mode for changing material activity")
    boundaries = doc["boundaries"]
    initial, ambient, film = (boundaries[key] for key in ("initial_K", "ambient_K", "film_W_m2K"))
    require(np.isfinite([initial, ambient, film]).all() and min(initial, ambient) > 0 and film > 0,
            "An initial and ambient absolute temperature plus positive convection are required")
    require(set(boundaries) <= {"initial_K", "ambient_K", "film_W_m2K", "release_max_K", "release_max_delta_alpha", "fixture"},
            "Unknown boundary fields. The generic native thermal path supports exposed-face convection")
    options = doc["solver"]
    dt = Fraction(str(options["max_step_s"]))
    require(dt > 0 and (moves[-1].right_s+dt-1e-15)/dt < 513, "Use at most 512 physical increments for this backend")
    settings = boundaries | {"release_max_K":boundaries.get("release_max_K", ambient+1),
                             "release_max_delta_alpha":boundaries.get("release_max_delta_alpha", .008)}
    require(settings["release_max_K"] > 0 and 0 <= settings["release_max_delta_alpha"] <= 1, "Invalid release criteria")
    existing = tuple(Existing(track(r), tuple(r["xy_bounds_m"])) for r in doc["existing"])
    laser = doc["laser"]
    require(laser["power_basis"] == "effective_W", "Path power must be effective absorbed W with its own provenance")
    present(laser["source"], "effective laser power source")
    process = compact(compile_process(axes, existing, moves, max_step=dt, beam_radius_m=laser["radius_m"],
                                     cutoff_sigma=laser["cutoff_sigma"], overlap_policy=doc["overlap_policy"]))
    require(0 < len(process.intervals) <= 512, "The birth/event clock requires 1–512 solved increments")
    cards = material_cards(doc, directory)
    selected = set(map(int, process.mesh.material_ids))
    require(selected <= set(cards), f"Occupied cells reference missing materials {sorted(selected-set(cards))}")
    cards = {k:cards[k] for k in sorted(selected)}
    if purpose == "prediction":
        require(all(row["classification"] != "SYNTHETIC_BENCHMARK" for row in cards.values()),
                "Predictions require measured or traceable literature materials")
        require(doc.get("baseline_evidence"), "A prediction requires its validated baseline evidence")
        for item in doc["baseline_evidence"]:
            verified_sha((directory / item["path"]).resolve(strict=True), item["sha256"])
    thermal = {mid:thermal_properties(raw["thermal"]) for mid,raw in cards.items()}
    if mode in CURE_MODES:
        for card in cards.values():
            material_cure(card, directory, feedback=mode != "THERMAL_CURE", purpose=purpose)
    if mode in STRUCTURE_MODES:
        for card in cards.values():
            require(bool(card.get("mechanical")), f"{card['name']}: a structural material card is required")
    return process, settings, cards, thermal
