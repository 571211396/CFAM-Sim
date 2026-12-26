"""Read the author's XYZCF robot format and map it to simulation events."""

from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import math
import re

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_workbench import project


DEVICE_PROFILE = "AUTHOR_G21_G90_T1_M101_U1_XYZCF"
HEADER = ("G21", "G90", "T1", "M101", "U1")
NUM = r"[+-]?\d+\.\d{2}"
ROW = re.compile(rf"G1\s+X({NUM})\s+Y({NUM})\s+Z({NUM})\s+C({NUM})\s+F([1-9]\d*)\s*\Z")
ROLES = {"deposit", "travel", "retract"}


@dataclass(frozen=True)
class Target:
    line: int
    xyz_mm: tuple[str, str, str]
    c_deg: str
    f_word: int
    program_plane: int


def parse(path):
    path = Path(path).resolve(strict=True)
    source = path.read_bytes()
    require(len(source) <= 16 * 1024**2 and not source.startswith(b"\xef\xbb\xbf"),
            "XYZCF reference format requires bounded UTF-8 without BOM")
    text = source.decode("utf-8")
    rows = [(n, re.split(r"[;；]", s, 1)[0].strip()) for n, s in enumerate(text.splitlines(), 1)]
    rows = [(n, s) for n, s in rows if s]
    require(tuple(s for _, s in rows[:5]) == HEADER,
            "Unrecognized header. This profile requires the documented G21/G90/T1/M101/U1 sequence")
    targets, planes = [], []
    controls = [
        {"line":n, "word":s, "meaning":meaning}
        for (n,s),meaning in zip(rows[:5],("millimetres","absolute Wobj coordinates","select head A",
                           "extend head A","select U1 work object"),strict=True)
    ]
    for line,command in rows[5:]:
        match = ROW.fullmatch(command)
        require(match is not None, f"Robot line {line}: unsupported device word or malformed XYZCF target: {command[:80]}")
        x, y, z, c, f = match.groups()
        if not planes or float(z) != float(planes[-1]):
            planes.append(z)
        targets.append(Target(line,(x,y,z),c,int(f),len(planes)))
    require(len(targets)>1,"At least two real robot targets are required")
    return {"format":DEVICE_PROFILE,"original":str(path),"sha256":sha256(source).hexdigest().upper(),
            "targets":targets,"plane_levels_Z_mm":planes,"controls":controls,
            "coordinate_status":"ABSOLUTE_U1_WOBJ_AS_STORED","C_word":"Tool orientation, no automatic fibre-angle mapping",
            "first_target":"Work-object position anchor only; motion to this point is unspecified",
            "native_newline":"CRLF" if "\r\n" in text and "\n" not in text.replace("\r\n","") else "NON_CRLF_READ_ONLY"}


def exact_m(words):
    return tuple(Fraction(word) / 1000 for word in words)


def move_rows(parsed):
    targets = parsed["targets"]
    for left,right in zip(targets,targets[1:]):
        a,b = exact_m(left.xyz_mm),exact_m(right.xyz_mm)
        yield left,right,a,b,math.dist(a,b)


def preview(parsed):
    lengths = {"same_plane_m":0.,"cross_plane_m":0.}
    records=[]
    for left,right,a,b,length in move_rows(parsed):
        same = left.program_plane == right.program_plane
        lengths["same_plane_m" if same else "cross_plane_m"] += length
        records.append({"start_line":left.line,"end_line":right.line,"start_wobj_m":list(map(float,a)),
                        "end_wobj_m":list(map(float,b)),"plane":right.program_plane if same else None,
                        "target_plane":right.program_plane,"F_word":right.f_word,
                        "classification":"UNASSIGNED_SAME_PLANE" if same else "UNASSIGNED_BETWEEN_PLANES",
                        "travel_length_m":length})
    result={k:v for k,v in parsed.items() if k!="targets"}
    return result | {"targets":len(parsed["targets"]),"segments":len(records),"lengths":lengths,
                     "timing_status":"UNVERIFIED_F_WORD_UNIT","deposition_status":"REQUIRES_REVIEWED_SEGMENT_MAP",
                     "proposed_segments":records}


def rigid_xy(frame, point):
    xyz = tuple(float(x) for x in point)
    angle = math.radians(frame["simulation_rotation_deg"])
    c,s = math.cos(angle),math.sin(angle)
    x,y,z=xyz
    offset=frame["simulation_offset_m"]
    return [c*x-s*y+offset[0],s*x+c*y+offset[1],z+offset[2]]


def standard_events(parsed, profile):
    """Apply user-sourced simulation states; no robot instructions are emitted."""
    require(profile["path_sha256"].upper()==parsed["sha256"],"Segment map does not bind the original device file")
    require(profile["feed_unit"] in {"mm/min","mm/s"} and profile.get("feed_source"),
            "Supply the actual F-word velocity unit and its source")
    frame=profile["frame"]
    require(frame.get("source") and len(frame["simulation_offset_m"])==3 and
            all(math.isfinite(v) for v in [*frame["simulation_offset_m"],frame["simulation_rotation_deg"]]),
            "Specify the work-object mapping and its evidence before compiling")
    anchors = list(move_rows(parsed))
    available = {r.line for _,r,*_ in anchors}
    assignments={}
    for marker in profile["segments"]:
        role=marker["role"]
        lo,hi=marker["first_target_line"],marker["last_target_line"]
        require(role in ROLES and lo<=hi and lo in available and hi in available and marker.get("source"),
                "Every segment classification needs a real line range, role and source")
        for line in available:
            if lo<=line<=hi:
                require(line not in assignments,f"Robot line {line}: more than one assigned state")
                assignments[line]=marker
    require(set(assignments)==available,"Unmapped robot segment: all target intervals require review")
    dwell={}
    for row in profile.get("dwells",[]):
        line=row["after_target_line"]
        require(line in available and line not in dwell and row.get("source") and Fraction(row["duration_s"])>0,
                "Explicit dwell requires target line, positive duration and process evidence")
        dwell[line]=row

    events,mapping=[],[]
    for left,right,a,b,length in anchors:
        marker=assignments[right.line]
        role=marker["role"]
        require(length>0,f"Robot line {right.line}: zero length target; provide an explicit dwell instead")
        require(role!="deposit" or left.program_plane==right.program_plane,
                f"Robot line {right.line}: nonplanar deposition cannot be published with the planar HEX8 compiler")
        speed=Fraction(right.f_word,60000 if profile["feed_unit"]=="mm/min" else 1000)
        points=[rigid_xy(frame,p) for p in (a,b)]
        row={"kind":"deposit" if role=="deposit" else "travel", "points_m":points,"speed_m_s":float(speed),
             "laser_W":0.,"head_id":marker.get("head_id","A")}
        if role=="deposit":
            row.update({k:marker[k] for k in ("layer","track","material","width_m")})
            if "fiber_angle_deg" in marker:
                row["fiber_angle_deg"]=marker["fiber_angle_deg"]
            row["laser_W"]=marker.get("effective_laser_W",0.)
            require(row["laser_W"]>=0 and row["width_m"]>0 and row["layer"]>=1 and row["material"]>=1,
                    f"Robot line {right.line}: invalid signed deposition fields")
        events.append(row)
        mapping.append({"event":len(events),"start_line":left.line,"end_line":right.line,"role":role,
                        "F_word":right.f_word,"velocity_m_s":float(speed),"length_Wobj_m":length,
                        "C_deg_raw":right.c_deg,"source":marker["source"],"laser_W":row["laser_W"]})
        if right.line in dwell:
            mark=dwell[right.line]
            duration=Fraction(mark["duration_s"])
            events.append({"kind":"dwell","points_m":[points[-1]],"duration_s":str(duration),"laser_W":0.})
            mapping.append({"event":len(events),"end_line":right.line,"role":"dwell","source":mark["source"],"laser_W":0.})
    from ansys_simulation_agent.apdl_platform_phase6.cases import declared_motion
    for row,motion in zip(mapping,declared_motion(events),strict=True):
        row.update(start_s=str(motion.left_s),end_s=str(motion.right_s))
    return {"format":"events_si","events":events,"import_sha256":parsed["sha256"],
            "import_source":parsed["original"],"mapping":mapping,"time_s":mapping[-1]["end_s"],
            "simulation_profile":project.identity(profile)}


def export_preview(source, output, profile=None):
    parsed=parse(source)
    record=preview(parsed)
    if profile is not None:
        record["simulation"]=standard_events(parsed,project.load_json(profile))
    target=project.output_directory(output)
    project.write_exclusive(target,record)
    return {k:v for k,v in record.items() if k not in {"proposed_segments","simulation"}} | {"output":str(target)}
