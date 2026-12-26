"""Configuration and compilation for general structured multitrack cases."""

from dataclasses import asdict
from fractions import Fraction
import tomllib

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require
from .geometry import Existing, compile_process
from .paths import Track, make_motion, parse_gcode
from .thermal import ThermalMaterial


def track(record):
    return Track(record["layer"],record["track"],record["material"],record["width_m"],record.get("fiber_angle_deg"))


def declared_motion(rows):
    clock=Fraction(0)
    previous=None
    for row in rows:
        points=row["points_m"]
        require(previous is None or np.array_equal(points[0],previous),
                "Declared motions must share endpoints; explicitly insert non-deposition travel")
        kind=row["kind"]
        stop=row.get("until_s")
        duration=row.get("duration_s")
        require(stop is None or duration is None,"A stationary event can set duration or end time")
        span=Fraction(stop)-clock if stop is not None else Fraction(duration) if duration is not None else None
        if kind=="release":
            require(span is None or span==0,"A release is instantaneous")
            span=Fraction(0)
        motion=make_motion(clock,points,row.get("speed_m_s",0.),row.get("laser_W",0.),kind,
                           track(row) if kind=="deposit" else None,duration=span)
        clock=motion.right_s
        previous=points[-1]
        yield motion


def resolve_case(data, name):
    """Resolve reusable routes and track assignments to the existing compiler format."""
    case = data["case"][name]
    if data["schema"] == "APDL_PHASE6_MULTITRACK_V1":
        return case
    require(set(case) <= {"route", "process", "track_overrides"},
            "A reusable case selects one route, process options and track overrides")
    route = data["route"][case["route"]]
    require(set(route) == {"motion"} or set(route) in ({"gcode"}, {"gcode", "stationary"}),
            "Choose explicit motions or G-code. A stationary suffix is only valid for G-code")
    catalog = data["track"]
    process = case.get("process", {})
    require(set(process) <= set(data["process"]), "Unknown process override")
    overrides = case.get("track_overrides", {})
    allowed = {"material", "width_m", "fiber_angle_deg"}
    require(set(overrides) <= set(catalog)
            and all(isinstance(row, dict) and set(row) <= allowed for row in overrides.values()),
            "Track overrides must name catalog tracks and only change material, width or fiber angle")
    used_tracks = set()

    def expand(row):
        key = row.get("track")
        require(key in catalog and not ({"layer"} | allowed) & row.keys(),
                "Declare a track's layer, material, width and fiber angle in its catalog or case override")
        require(set(catalog[key]) <= ({"layer"} | allowed),
                "Unknown track setting")
        used_tracks.add(key)
        return row | catalog[key] | overrides.get(key, {})

    result = {"existing": [expand(row) for row in data.get("existing", [])],
              "process": process}
    if "motion" in route:
        result["motion"] = [
            expand(row) if row["kind"] == "deposit" else row for row in route["motion"]
        ]
        require(all(row["kind"] == "deposit" or not ({"track", "layer"} | allowed) & row.keys()
                    for row in result["motion"]),
                "Non-depositing route events cannot assign a deposition track")
    else:
        result["gcode"] = route["gcode"] | {
            "track_metadata": [expand(row) for row in route["gcode"]["track_metadata"]]
        }
        if "stationary" in route:
            result["stationary"] = route["stationary"]
    require(set(overrides) <= used_tracks,
            "A case override names a track absent from its route")
    return result


def read_case(path,name):
    with path.open("rb") as file:
        data=tomllib.load(file)
    require(data["schema"] in {"APDL_PHASE6_MULTITRACK_V1", "APDL_PHASE6_MULTITRACK_V2"} and data["units"]=="SI"
            and data["classification"]=="SYNTHETIC_BENCHMARK","The Phase 6 offline demo requires an SI benchmark")
    case=resolve_case(data,name)
    settings=data["process"]|case.get("process",{})
    axes=[np.asarray(data["grid"][f"{a}_m"],dtype=float) for a in "xyz"]
    existing=tuple(Existing(track(row),tuple(row["xy_bounds_m"])) for row in case["existing"])
    modes=tuple(key for key in ("gcode","motion") if key in case)
    require(len(modes)==1,"Choose explicit motions or G-code")
    if modes[0]=="motion":
        motions=tuple(declared_motion(case["motion"]))
    else:
        entry=case["gcode"]
        file=(path.parent/entry["path"]).resolve(strict=True)
        require(file.is_relative_to(path.parent) and file.drive.upper()==__import__("ansys_simulation_agent.portable",fromlist=["DRIVE"]).DRIVE,"Keep the source G-code with the SI case")
        marked={row["line"]:track(row) for row in entry["track_metadata"]}
        require(len(marked)==len(entry["track_metadata"]),"Duplicate G-code metadata line")
        motions=parse_gcode(file.read_text("utf-8"),marked,tool_materials={int(k):v for k,v in entry["tools"].items()},
                            chord_error_m=entry["chord_error_m"],power_W_per_unit=entry["power_W_per_unit"])
        if "stationary" in case:
            start=motions[-1].right_s
            tail=[]
            for row in case["stationary"]:
                span=Fraction(row.get("until_s",str(start)))-start
                motion=make_motion(start,(motions[-1].points_m[-1],),0.,0.,row["kind"],duration=span)
                tail.append(motion)
                start=motion.right_s
            motions+=tuple(tail)
    definition=compile_process(axes,existing,motions,max_step=Fraction(settings["max_step_s"]),
                               beam_radius_m=settings["beam_radius_m"],cutoff_sigma=settings["cutoff_sigma"],
                               overlap_policy=settings["overlap_policy"])
    selected={int(k) for k in definition.mesh.material_ids}
    material={int(key):row for key,row in data["material"].items() if int(key) in selected}
    require(set(material)==selected,"Every occupied material needs a synthetic material card")
    thermal={i:ThermalMaterial(row["density_kg_m3"],row["heat_capacity_J_kgK"],
                                tuple(row["conductivity_W_mK"]),row["birth_K"]) for i,row in material.items()}
    return definition,settings,material,thermal


def inventory(process):
    mesh=process.mesh
    rows=[]
    for eid,mid,region,birth,cell,volume,rotation in zip(mesh.element_ids,mesh.material_ids,mesh.regions,
                    mesh.first_active_step,process.cells,mesh.volume_m3,mesh.axes,strict=True):
        rows.append({"element":int(eid),"layer":cell.track.layer,"track":cell.track.name,"material":int(mid),
                     "region":str(region),"birth_s":str(cell.time_s),"first_active_increment":int(birth),
                     "volume_m3":float(volume),"axes_in_global_columns":rotation.tolist(),
                     "source_motion":cell.motion})
    timeline=[{**{k:v for k,v in asdict(motion).items() if k!="source_line" or v is not None},
               "left_s":str(motion.left_s),"right_s":str(motion.right_s)}
              for motion in process.motions]
    steps=[]
    for frame in process.intervals:
        steps.append({"increment":frame.index,"left_s":str(frame.left_s),"right_s":str(frame.right_s),
                      "motion":frame.motion,"born":mesh.element_ids[frame.born].tolist(),
                      "active":mesh.element_ids[frame.active].tolist(),"exposed_faces":[
                          {"element":face.element_id,"face":face.face_number,"area_m2":face.area_m2}
                          for face in frame.convection_faces],
                      "face_heat_W_m2":[[e,f,q] for (e,f),q in sorted(frame.heat.items())],
                      "beam_balance":frame.source_audit})
    return {"classification":"SYNTHETIC_BENCHMARK","units":"SI","mesh_sha256":mesh.fingerprint(),
            "nodes":mesh.node_xyz_m.tolist(),"connectivity_1_based":(mesh.connectivity+1).tolist(),
            "material_regions":rows,"motions":timeline,"increments":steps,"overlap_resolution":process.overlaps}
