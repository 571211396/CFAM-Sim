"""Nozzle-relative surface sources on the compiled material-birth clock."""

from bisect import bisect_right
from dataclasses import dataclass, replace
from fractions import Fraction
from math import atan2, cos, fsum, isclose, isfinite, radians, sin

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_platform_phase6.paths import arc_fractions
from ansys_simulation_agent.apdl_workbench_v11 import sources

from . import beam_projection


EXAMPLE_SOURCE = {"id":"laser_a", "enabled":True, "tracking":"FOLLOW_NOZZLE", "offset_frame":"NOZZLE_LOCAL",
                  "offset_m":[0.,0.,0.], "radius_m":.001, "cutoff_radius_ratio":3., "active_kinds":["deposit"],
                  "surface":{"type":"TOPMOST"}, "power":{"basis":"EFFECTIVE_W", "W":0., "source":"待填写工艺来源"}}


def bind(doc, *, geometry_only=False):
    """Bind alternate heads before geometry. Changing a preset material is explicit."""
    system = doc["laser_system"]
    rows = system.get("heads", [])
    heads = {r["id"]:r for r in rows}
    require(len(heads) == len(rows) and all(isinstance(h,str) and h for h in heads),
            "Duplicate or invalid print head IDs")
    cycle = system.get("alternation", [])
    require(len(set(cycle)) == len(cycle) and set(cycle) <= set(heads), "Invalid head alternation")
    assigned = {}
    cursor = 0
    if doc["path"]["format"] != "events_si":
        require(not heads, "Multi-head assignment requires canonical SI events")
        return heads
    for event in doc["path"]["events"]:
        h = event.get("head_id")
        if event["kind"] == "deposit" and heads:
            key = event["layer"], event["track"]
            if h is None:
                h = assigned.get(key)
                if h is None:
                    require(bool(cycle), "Provide a head ID or an explicit alternation")
                    h = cycle[cursor % len(cycle)]
                    cursor += 1
            require(h in heads and assigned.setdefault(key, h) == h, "A continuing track cannot change head")
            require(event.get("material") in (None, heads[h]["material"]), "Track and head refer to different material cards")
            event["material"] = heads[h]["material"]
        require(h is None or h in heads, "The non-deposition event references an unknown head")
        require(event.get("laser_W", 0.) == 0, "Remove legacy event power when using independent beams")
        event["head_id"] = h
    if not geometry_only:
        require(all(isinstance(h.get("source"), str) and h["source"].strip() for h in heads.values()),
                "Print-head material and temperature must have an identified source")
    return heads


def fraction(value):
    return Fraction(str(value))


def spans(raw, *, start, stop, label):
    spans = []
    for row in raw:
        a, b = fraction(row["start"]), fraction(row["stop"])
        factor = row.get("factor", 1.)
        require(start <= a < b <= stop and (not spans or spans[-1][1] <= a)
                and type(factor) in (int, float) and isfinite(factor) and factor >= 0,
                f"Invalid or overlapping {label} source schedule")
        spans.append((a,b,factor))
    return tuple(spans)


def xyz(values, label):
    require(isinstance(values, (list,tuple)) and len(values) == 3 and
            all(type(x) in (float,int) and isfinite(x) for x in values), f"{label} needs finite X/Y/Z coordinates in metres")
    return tuple(map(float, values))


class NozzleClock:
    """One motion clock for positions and heading. A zero-time turn uses the outgoing chord."""

    def __init__(self, motions, events, initial_heading=None):
        self.motions = motions
        self.heads, self.segments, self.turns = [], [], set()
        yaw, head = None if initial_heading is None else radians(initial_heading), None
        for motion, event in zip(motions, events, strict=True):
            head = event.get("head_id") or head
            self.heads.append(head)
            segments = [(motion.left_s, yaw)]
            if len(motion.points_m) > 1:
                points = np.asarray(motion.points_m)
                ratios = arc_fractions(points)
                for ratio, (dx, dy, _) in zip(ratios[:-1], np.diff(points, axis=0), strict=True):
                    if dx == 0 and dy == 0:
                        continue
                    # Birth coordinates use the same arc convention and 12-place path fraction.
                    time = motion.left_s+(motion.right_s-motion.left_s)*Fraction(f"{ratio:.12f}")
                    direction = atan2(dy, dx)
                    if time == motion.left_s:
                        segments[0] = time, direction
                    elif yaw is None or abs(sin(direction-yaw)) > 1e-12 or cos(direction-yaw) < 0:
                        self.turns.add(time)
                        segments.append((time, direction))
                    yaw = direction
            times, values = zip(*segments, strict=True)
            self.segments.append((times, values))

    def pose(self, index, when):
        times, values = self.segments[index]
        return self.motions[index].position_at(when), values[bisect_right(times, when)-1]


def offset_of(raw):
    key = raw.get("offset_frame", "NOZZLE_LOCAL")
    offset = raw.get("offset_m", [0.,0.,0.])
    if key in {"PRINT_TANGENT_XY", "GLOBAL_XY"}:
        require(len(offset) == 2, "Legacy XY offsets have two components. Choose NOZZLE_LOCAL or GLOBAL_XYZ for three")
        key = "NOZZLE_LOCAL" if key == "PRINT_TANGENT_XY" else "GLOBAL_XYZ"
        offset = [*offset, 0.]
    require(key in {"NOZZLE_LOCAL", "GLOBAL_XYZ"}, "Unknown nozzle offset frame")
    return key, xyz(offset, "Nozzle offset")


def knots(rows, name, end, read, minimum):
    times = tuple(fraction(row["time_s"]) for row in rows)
    require(len(times) >= minimum and all(0 <= t <= end for t in times) and
            all(a < b for a, b in zip(times,times[1:])), f"Invalid {name} time knots")
    return times, tuple(read(row) for row in rows)


def interpolate(curve, time, *, end_value=None):
    times, values = curve
    if time < times[0] or time > times[-1]:
        return end_value
    index = bisect_right(times, time)-1
    if index == len(times)-1 or time == times[index]:
        return values[index]
    ratio = float((time-times[index])/(times[index+1]-times[index]))
    a, b = values[index:index+2]
    if isinstance(a, tuple):
        return tuple(x+ratio*(y-x) for x,y in zip(a,b,strict=True))
    return a+ratio*(b-a)


@dataclass(frozen=True)
class Beam:
    row: dict
    power_W: float
    radii: tuple[float,float]
    spot_yaw: float
    rotate_spot: bool
    cutoff: float
    target: dict
    allowed: frozenset
    clock: tuple
    relative: dict
    curve: tuple
    tracking: str
    position: tuple

    def placement(self, nozzle, yaw, when):
        if self.tracking == "FIXED":
            return self.position
        if self.tracking == "INDEPENDENT":
            return interpolate(self.position, when)
        coordinates, (x,y,z) = self.position
        if coordinates == "NOZZLE_LOCAL" and (x or y):
            if yaw is None:
                return None
            x,y = x*cos(yaw)-y*sin(yaw), x*sin(yaw)+y*cos(yaw)
        return tuple(a+b for a,b in zip(nozzle,(x,y,z),strict=True))

    def power(self, i, event, head, when):
        if not self.row["enabled"] or event.kind not in self.allowed or self.row.get("head_id") not in (None,head):
            return 0.
        value = self.power_W
        for schedule in (self.clock, self.relative.get(i, ())):
            if schedule:
                value *= next((a for l,r,a in schedule if l <= when < r), 0.)
        if self.curve:
            value *= interpolate(self.curve,when,end_value=0.)
        if self.tracking == "INDEPENDENT" and not self.position[0][0] <= when <= self.position[0][-1]:
            return 0.
        require(isfinite(value), "Effective beam power overflow")
        return float(value)


def prepare(system, grid, motions, events, *, unit_response=False):
    rows = system["sources"]
    heads = {r["id"] for r in system.get("heads", [])}
    require(isinstance(rows,list) and len({s["id"] for s in rows}) == len(rows)
            and all(isinstance(s["id"],str) and s["id"].strip() for s in rows), "Beam IDs must be unique")
    angle = system.get("initial_heading_deg")
    require(angle is None or type(angle) in (float,int) and isfinite(angle), "Invalid initial nozzle heading")
    nozzle = NozzleClock(motions, events, angle)
    end = motions[-1].right_s
    specs, breaks = [], set(nozzle.turns)
    for s in rows:
        require(set(s) <= {"id","head_id","enabled","radius_m","spot","cutoff_radius_ratio","surface","power",
                          "active_kinds","schedule","path_schedule","power_curve","tracking","offset_frame","offset_m",
                          "trajectory","center_m"}, "Surface beam options describe a footprint, without emitter or optical-axis input")
        require(s.get("head_id") in {None,*heads} and type(s["enabled"]) is bool,
                "Beam needs a known optional head and an explicit on/off state")
        require(("spot" in s) != ("radius_m" in s), "Choose a circular radius or an elliptical spot")
        spot = s.get("spot", {"radii_m":[s.get("radius_m"),s.get("radius_m")]})
        require(set(spot) <= {"radii_m","angle_deg","angle_frame"} and len(spot["radii_m"])==2,
                "Gaussian spots need two 1/e² radii")
        radii = tuple(sources._number(r, "1/e² radius", positive=True) for r in spot["radii_m"])
        cutoff = sources._number(s["cutoff_radius_ratio"], "cutoff", positive=True)
        phi, phi_frame = spot.get("angle_deg", 0.), spot.get("angle_frame", "GLOBAL")
        require(type(phi) in (float,int) and isfinite(phi) and phi_frame in {"GLOBAL","NOZZLE"}, "Invalid spot orientation")
        require(not unit_response or "power" not in s, "Unit-response optics must not claim an actual beam power")
        power = 1. if unit_response else sources.powers(s)
        target = s.get("surface", {"type":"TOPMOST"})
        require(target["type"] in {"TOPMOST", "FIXED_TOP_Z"} and set(target) <= {"type","z_m"}, "Unsupported target surface")
        if "z_m" in target:
            require(target["type"]=="FIXED_TOP_Z" and isfinite(target["z_m"]) and
                    np.any(np.isclose(grid[2], target["z_m"], atol=1e-12, rtol=0)), "Fixed target is not a grid plane")
        allowed = frozenset(s.get("active_kinds", ["deposit"]))
        require(allowed and allowed <= {"deposit", "travel", "dwell", "cool"}, "Invalid beam activity")
        tracking = s.get("tracking", "FOLLOW_NOZZLE")
        position_records = {"offset_frame","offset_m","center_m","trajectory"} & s.keys()
        if tracking == "FOLLOW_NOZZLE":
            require(position_records <= {"offset_frame","offset_m"}, "A following beam takes nozzle offsets")
            position = offset_of(s)
        elif tracking == "FIXED":
            require(position_records == {"center_m"}, "A fixed beam needs a global footprint center")
            position = xyz(s["center_m"], "Fixed footprint")
        else:
            require(tracking == "INDEPENDENT" and position_records == {"trajectory"}, "Specify a global beam trajectory")
            position = knots(s["trajectory"], "beam trajectory", end, lambda r:xyz(r["center_m"], "Beam trajectory"), 2)
            breaks.update(position[0])
        clock = spans([{"start":r["start_s"], "stop":r["stop_s"], "factor":r.get("power_factor",1.)}
                       for r in s.get("schedule",[])], start=Fraction(0), stop=end, label="time")
        curve = knots(s["power_curve"], "power curve", end, lambda r:sources._number(r["power_factor"], "power factor"), 2) if "power_curve" in s else ()
        route = spans(s.get("path_schedule", []), start=Fraction(0), stop=Fraction(1), label="path")
        relative = {}
        # A switch never resamples another beam: retain configured breakpoints even when off.
        breaks.update(x for l,r,_ in clock for x in (l,r))
        if curve:
            breaks.update(curve[0])
        for i, motion in enumerate(motions):
            if route and s.get("head_id") in (None,nozzle.heads[i]) and motion.kind in allowed and len(motion.points_m)>1:
                d = motion.right_s-motion.left_s
                relative[i] = tuple((motion.left_s+a*d, motion.left_s+b*d, p) for a,b,p in route)
                breaks.update(x for l,r,_ in relative[i] for x in (l,r))
        specs.append(Beam(s, power, radii, radians(phi), phi_frame=="NOZZLE" and radii[0]!=radii[1],
                          cutoff, target, allowed, clock, relative, curve, tracking, position))
    return specs, breaks, nozzle


def map_loads(process, grid, specs, nozzle, *, unit_response=False, indexed=None):
    updated = []
    totals = {beam.row["id"]:{name:0. for name in ("nominal","mapped","clipped_unmapped","existing","deposited")}
              for beam in specs}
    for frame in process.intervals:
        i = frame.motion
        motion = process.motions[i]
        when = (frame.left_s+frame.right_s)/2
        position, yaw = nozzle.pose(i,when)
        dt = float(frame.right_s-frame.left_s)
        combined, ledger = {}, []
        if indexed is None and (frame.index==1 or frame.born.any()):
            faces = beam_projection.top_faces(frame, process.mesh, process.cells)
        for beam in specs:
            power = beam.power(i,motion,nozzle.heads[i],when)
            point = beam.placement(position,yaw,when)
            require(not power or point is not None and (not beam.rotate_spot or yaw is not None),
                    f"Beam {beam.row['id']} needs the initial in-plane nozzle heading before this stationary or vertical motion")
            angle = beam.spot_yaw+(yaw if beam.rotate_spot and yaw is not None else 0.)
            plane = beam.target.get("z_m")
            if beam.target["type"]=="FIXED_TOP_Z" and plane is None and point is not None:
                plane = point[2]
                require(not power or np.any(np.isclose(grid[2], plane, atol=1e-12, rtol=0)),
                        "The beam reference Z is not on an exposure plane at the load sample")
            visible = (indexed.footprint(frame.index,point,beam.radii,beam.cutoff)
                       if indexed is not None and point is not None else (() if indexed is not None else faces))
            audit = beam_projection.project(visible,point,beam.radii,angle,beam.cutoff,power,plane) if point is not None else {
                "center_intercept_m":None,"faces":[],"P_nominal_W":0.,"P_FE_applied_total_W":0.,
                "P_to_exposed_previous_layer_W":0.,"P_to_active_new_layer_W":0.,"P_outside_cutoff_W":0.,
                "P_outside_active_footprint_W":0.,"P_filtered_by_target_Z_W":0.,
                "source_partition_residual_W":0.,"FE_partition_residual_W":0.}
            for row in audit["faces"]:
                key = row["element"],row["face"]
                combined[key] = combined.get(key,0.)+row["flux_W_m2"]
            if indexed is not None:
                audit["mapped_face_count"] = len(audit.pop("faces"))
            mapped = audit["P_FE_applied_total_W"]
            total = totals[beam.row["id"]]
            for name, value in (("nominal",power),("mapped",mapped),("clipped_unmapped",power-mapped),
                                ("existing",audit["P_to_exposed_previous_layer_W"]),
                                ("deposited",audit["P_to_active_new_layer_W"])):
                total[name] += value*dt
            ledger.append({"id":beam.row["id"], "enabled":beam.row["enabled"], "emitting":power>0,
                           "tracking":beam.tracking, "spot_reference_m":point, "xy_m":point[:2] if point else None,
                           "radii_m":beam.radii, "angle_rad":angle, "cutoff_radius_ratio":beam.cutoff,
                           "target_z_m":plane, "P_mapped_increment_J":mapped*dt, "P_mapped_cumulative_J":total["mapped"], **audit})
        area = (indexed.area if indexed is not None else
                {(f.element_id,f.face_number):f.area_m2 for f in frame.convection_faces}.__getitem__)
        mapped = fsum(row["P_FE_applied_total_W"] for row in ledger)
        require(isclose(fsum(area(key)*q for key,q in combined.items()), mapped, rel_tol=1e-12, abs_tol=1e-12),
                "Sum of individual beam integrals differs from the loaded faces")
        require(all(process.cells[e-1].time_s<=frame.left_s and frame.active[e-1] for e,_ in combined),
                "An unborn element received a beam load")
        updated.append(replace(frame, heat={} if unit_response else combined, source_audit={
            "P_nominal_W":0. if unit_response else fsum(row["P_nominal_W"] for row in ledger),
            "P_FE_applied_total_W":0. if unit_response else mapped,
            "evidence":"UNIT_GEOMETRIC_RESPONSE" if unit_response else "CONFIGURED_EFFECTIVE_LOAD",
            "sample_s":str(when), "birth_applied_at_s":str(frame.left_s), "nozzle_m":position,
            "heading_xy":None if yaw is None else [cos(yaw),sin(yaw)], "head_id":nozzle.heads[i], "sources":ledger}))
    return replace(process, intervals=tuple(updated)), totals
