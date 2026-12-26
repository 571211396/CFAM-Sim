"""Read device files without inferring extrusion or laser commands from motion."""

from fractions import Fraction
from hashlib import sha256
from math import hypot, isfinite, sqrt
from pathlib import Path
import re

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require, verified_sha
from ansys_simulation_agent.apdl_platform_phase6.paths import sampled_arc


WORD = re.compile(r"([A-Z])([+-]?(?:\d+(?:\.\d*)?|\.\d+))")
LAYER = re.compile(r"\s*layer\s+(\d+)\s*", re.I)
HEAD_COMMANDS = {"M101": "A_EXTEND", "M102": "A_RETRACT", "M103": "B_EXTEND", "M104": "B_RETRACT"}


def words(code):
    found = list(WORD.finditer(code))
    require(bool(found) and not WORD.sub("", code).strip(), "Unrecognized device syntax")
    pairs = [(match[1], Fraction(match[2])) for match in found]
    if pairs[0][0] == "N":
        label = pairs.pop(0)[1]
        require(label >= 0 and label.denominator == 1 and pairs, "Invalid standalone line label")
    key,value = pairs[0]
    if key in "GMTU":
        command = key + (str(int(value)) if value.denominator == 1 else str(float(value)))
        return command,pairs[1:]
    return None,pairs


def corners(start, target, args, command, center_mode, chord_error):
    if command == "G1":
        require(not set(args) & {"I", "J", "R"}, "G1 cannot specify an arc center")
        return [start, target], float(np.linalg.norm(np.subtract(target, start)))
    require(not ("R" in args and set(args) & {"I", "J"}), "Use either radius or center")
    if "R" in args:
        radius = float(args["R"]) / 1000
        dx, dy = np.subtract(target, start)[:2]
        chord = hypot(dx, dy)
        require(chord > 0 and abs(radius) >= chord / 2, "Radius does not define this arc")
        sign = (1 if command == "G3" else -1) * (1 if radius > 0 else -1)
        h = sqrt(max(0., radius**2 - chord**2 / 4)) * sign
        i, j = dx / 2 - h * dy / chord, dy / 2 + h * dx / chord
    else:
        require(center_mode is not None and {"I", "J"} <= set(args),
                "An I/J arc needs G90.1 or G91.1 and both center coordinates")
        i, j = (float(args[axis]) / 1000 for axis in "IJ")
        if center_mode == "G90.1":
            i, j = i - start[0], j - start[1]
    points, length = sampled_arc(start, target, i, j, command == "G2", chord_error)
    return points.tolist(), length


def inspect(path, *, chord_error_m=5e-6):
    """Return physical motion geometry, nominal clock and all unbound commands."""
    p = Path(path).resolve(strict=True)
    require(p.drive.upper() == __import__("ansys_simulation_agent.portable",fromlist=["DRIVE"]).DRIVE, "Robot project data must reside on the workspace volume")
    require(isfinite(chord_error_m) and chord_error_m > 0, "Invalid arc chord error")
    mm = False
    mode = plane = center = tool = frame = layer = previous = feed = modal = orientation = None
    moves, commands, unknown, anchors, flags = [], [], [], [], []
    elapsed = Fraction(0)
    stalled = False
    require(p.stat().st_size <= 16*1024**2, "Bounded robot import supports files up to 16 MiB")
    payload = p.read_bytes()
    for number, raw in enumerate(payload.decode("utf-8-sig").splitlines(), 1):
        body, _, comment = raw.replace("；",";").partition(";")
        layer_match = LAYER.fullmatch(comment)
        if layer_match:
            layer = int(layer_match[1])
        if not body.strip():
            continue
        try:
            command, pairs = words(body)
            args = dict(pairs)
            require(len(args) == len(pairs), "Repeated word")
            if command in {"G21", "G90", "G91", "G17", "G90.1", "G91.1", "T1", "T2", "U1", "U2", *HEAD_COMMANDS}:
                require(not args, "Unexpected command operands")
                if command == "G21":
                    mm = True
                elif command in {"G90", "G91"}:
                    mode = command
                elif command == "G17":
                    plane = command
                elif command in {"G90.1", "G91.1"}:
                    center = command
                elif command.startswith(("T", "U")):
                    previous = orientation = None
                    if command.startswith("T"):
                        tool = command
                    else:
                        frame = command
                entry = {"line": number, "command": command, "role": HEAD_COMMANDS.get(command, "CONTROLLER_MODE")}
                commands.append(entry)
                if command in HEAD_COMMANDS:
                    flags.append(entry)
                continue
            if command is None and args.keys() == {"F"}:
                require(args["F"] > 0, "Expected positive modal F in mm/min")
                feed = args["F"]
                commands.append({"line":number,"command":"F","role":"MODAL_FEED","feed_mm_min":float(feed)})
                continue
            command = modal if command is None else command
            require(command in {"G1", "G2", "G3"}, f"Motion/process instruction {command} has no verified mapping")
            modal = command
            require(mm and mode and tool and frame, "G21, coordinate mode, tool and work object are required")
            require(set(args) <= set("XYZCFIJR") and bool(set(args) & set("XYZCIJR")), "Expected target or arc words")
            require(command == "G1" or (plane == "G17" and center is not None), "An arc needs G17 and an explicit center mode")
            require(previous is not None or (command == "G1" and mode == "G90" and set("XYZ") <= set(args)),
                    "The first target after a frame change needs absolute XYZ")
            feed = args.get("F", feed)
            require(feed is not None and feed > 0, "Expected positive modal F in mm/min")
            coordinates = tuple((previous[i] + args.get(key, 0)) if mode == "G91" else
                                args[key] if key in args else previous[i] for i, key in enumerate("XYZ"))
            target_orientation = orientation
            if "C" in args:
                require(mode == "G90" or orientation is not None, "Relative C requires known tool orientation")
                target_orientation = args["C"] if mode == "G90" else orientation + args["C"]
            target = [float(x) / 1000 for x in coordinates]
            require(all(isfinite(x) for x in target), "Nonfinite device coordinate")
            if previous is None:
                anchors.append({"line": number, "tool": tool, "frame": frame, "xyz_m": target,
                                "layer": layer, "C_deg":float(target_orientation) if target_orientation is not None else None})
            else:
                require(command == "G1" or target_orientation == orientation, "Changing C during an arc is outside the device profile")
                start = [float(x) / 1000 for x in previous]
                xyz, length = corners(start, target, args, command, center, chord_error_m)
                if length == 0:
                    flags.append({"line": number, "command": command, "role": "ZERO_XYZ_OR_ORIENTATION_ONLY"})
                else:
                    duration = Fraction(str(length)) * 60000 / feed
                    moves.append({"line": number, "command": command, "tool": tool, "frame": frame, "layer": layer,
                                  "points_m": xyz, "length_m": length, "feed_mm_min": float(feed),
                                  "C_deg":float(target_orientation) if target_orientation is not None else None,
                                  "left_nominal_s": str(elapsed), "right_nominal_s": str(elapsed + duration),
                                  "timeline_complete": not stalled})
                    elapsed += duration
            previous = coordinates
            orientation = target_orientation
        except (ValueError, TypeError, OverflowError) as exc:
            unknown.append({"line": number, "text": raw, "reason": str(exc)})
            stalled = True
    points = [point for row in moves for point in row["points_m"]]
    return {"source": str(p), "sha256":sha256(payload).hexdigest().upper(), "speed_basis": "Efort.cs F / 60 mm/s; commanded TCP feed",
            "targets_without_approach": len(moves) + len(anchors) + sum(
                e["role"] == "ZERO_XYZ_OR_ORIENTATION_ONLY" for e in flags),
            "motion_count": len(moves), "moves": moves, "initial_targets": anchors, "commands": commands,
            "unbound_motion_or_process": unknown, "mechanical_or_orientation_events": flags,
            "nominal_length_m": sum(r["length_m"] for r in moves),
            "nominal_motion_time_s": float(elapsed), "complete_process_time_proven": False,
            "planes_m": sorted({point[2] for point in points}), "layers": sorted({r["layer"] for r in moves if r["layer"]})}


def convert(report, profile):
    """Assign reviewed process semantics to every moving segment, by original line."""
    require(report["sha256"] == profile["source_sha256"], "Robot motion source changed")
    require(not report["unbound_motion_or_process"], "Resolve unbound device commands before process conversion")
    require(profile["classification"] in {"OFFLINE_GEOMETRY_SCENARIO", "REVIEWED_PROCESS"},
            "Declare the origin of the process assignments")
    require(profile.get("assignment_source"), "Process assignments need provenance")
    require(len(report["initial_targets"]) == 1, "Multiple tool/work frames need a registered common coordinate system")
    offset = np.asarray(profile["translation_m"], dtype=float)
    require(offset.shape == (3,) and np.isfinite(offset).all(), "Invalid translation to project coordinates")
    movements = {r["line"]:r for r in report["moves"]}
    require(bool(movements), "The device source contains no spatial moves")
    assignment = {}
    for block in profile["segments"]:
        require(block["kind"] in {"deposit", "travel"} and block["first_line"] <= block["last_line"],
                "Process assignments must classify moving segments explicitly")
        selected = [n for n in movements if block["first_line"] <= n <= block["last_line"]]
        require(bool(selected), "An assignment matched no original movements")
        for n in selected:
            require(n not in assignment, f"Multiple process assignments at line {n}")
            assignment[n] = block
    require(set(assignment) == set(movements), "Every device motion requires an explicit deposit/travel assignment")
    waiting = {}
    for pause in profile.get("stationary_after", []):
        n = pause["line"]
        require(n in movements and n not in waiting and pause["kind"] in {"cool", "dwell", "extruder"},
                "A stationary event must follow one known motion")
        require(Fraction(pause["duration_s"]) > 0 and pause.get("source"), "Stationary events need a measured or planned clock")
        waiting[n] = pause
    events, lineage = [], []
    for n, row in movements.items():
        block = assignment[n]
        event = {"kind": block["kind"], "laser_W": 0., "speed_m_s": row["feed_mm_min"]/60000,
                 "head_id": block.get("head_id"),
                 "points_m": (np.asarray(row["points_m"]) + offset).tolist()}
        if row["command"] in {"G2","G3"}:
            # The device clock follows the analytic arc. The mesh walks a
            # bounded chord approximation over that same elapsed time.
            dt = Fraction(row["right_nominal_s"])-Fraction(row["left_nominal_s"])
            event["duration_s"] = str(dt)
            event["speed_m_s"] = 0.
        if event["kind"] == "deposit":
            require(np.ptp(np.asarray(event["points_m"])[:, 2]) <= 1e-12,
                    f"Nonplanar deposition at line {n} is preview-only")
            event.update({key:block[key] for key in ("layer", "track", "width_m", "material")})
            event["fiber_angle_deg"] = block.get("fiber_angle_deg")
        invariant = {k:v for k,v in event.items() if k != "points_m"}
        previous = events[-1] if events else None
        if previous and "duration_s" not in event and {k:v for k,v in previous.items() if k != "points_m"} == invariant:
            require(previous["points_m"][-1] == event["points_m"][0], "Unregistered discontinuity in device path")
            previous["points_m"].extend(event["points_m"][1:])
        else:
            events.append(event)
        lineage.append({"line": n, "event": len(events), "tool": row["tool"], "frame": row["frame"],
                        "layer": row["layer"], "nominal_right_s": row["right_nominal_s"], "kind": event["kind"]})
        if n in waiting:
            pause = waiting[n]
            events.append({"kind": pause["kind"], "points_m": [event["points_m"][-1]], "laser_W": 0.,
                           "duration_s": str(Fraction(pause["duration_s"])), "head_id": pause.get("head_id")})
    return {"events": events, "lineage": lineage}


def verify_provenance(doc):
    review = doc.get("device_provenance")
    if review:
        for key in ("source", "profile", "machine_gate"):
            pin = review[key]
            verified_sha(Path(pin["path"]), pin["sha256"])
