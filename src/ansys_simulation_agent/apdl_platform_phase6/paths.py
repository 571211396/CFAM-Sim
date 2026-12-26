"""Physical-time motion records and a bounded Marlin-style G-code adapter."""

from dataclasses import dataclass, replace
from fractions import Fraction
import math
import re

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require


@dataclass(frozen=True)
class Track:
    layer: int  # One-based grid layer.
    name: str
    material: int
    width_m: float
    fiber_angle_deg: float | None = None  # Absolute angle from global +X in the layer.

    def __post_init__(self):
        require(type(self.layer) is int and self.layer>0 and type(self.material) is int and self.material>0
                and bool(self.name) and math.isfinite(self.width_m) and self.width_m>0
                and (self.fiber_angle_deg is None or math.isfinite(self.fiber_angle_deg)),
                "The deposited track needs positive layer, material, width and a valid fiber angle")


@dataclass(frozen=True)
class Motion:
    left_s: Fraction
    right_s: Fraction
    points_m: tuple
    speed_m_s: float
    laser_W: float
    kind: str
    track: Track | None = None
    source_line: int | None = None

    def __post_init__(self):
        xyz = np.asarray(self.points_m, dtype=float)
        require(isinstance(self.left_s,Fraction) and isinstance(self.right_s,Fraction)
                and 0<=self.left_s<=self.right_s and xyz.ndim==2 and xyz.shape[1]==3 and len(xyz)>=1
                and np.isfinite(xyz).all() and math.isfinite(self.speed_m_s) and self.speed_m_s>=0
                and math.isfinite(self.laser_W) and self.laser_W>=0,"Invalid motion clock, position or power")
        require(self.kind in {"deposit","travel","dwell","cool","release","extruder"}
                and (self.track is not None)==(self.kind=="deposit")
                and (self.right_s==self.left_s)==(self.kind=="release")
                and (len(xyz)>1)==(self.kind in {"deposit","travel"})
                and (len(xyz)==1 or np.all(np.linalg.norm(np.diff(xyz,axis=0),axis=1)>0)),
                "Only positive-duration material moves produce deposition; release is instantaneous")
        require(self.laser_W==0 or self.kind not in {"release","cool","extruder"},
                "Cooling, release and extruder-only moves must have zero laser power")

    def position_at(self, seconds):
        require(self.left_s<=seconds<=self.right_s,"Position sampled outside the motion")
        if len(self.points_m)==1:
            return self.points_m[0]
        xyz=np.asarray(self.points_m)
        knots=arc_fractions(xyz)
        fraction=float((seconds-self.left_s)/(self.right_s-self.left_s))
        return tuple(np.interp(fraction,knots,xyz[:,i]) for i in range(3))


def arc_fractions(points):
    lengths=np.linalg.norm(np.diff(points,axis=0),axis=1)
    result=np.r_[0.,np.cumsum(lengths)]
    return result/result[-1]


def make_motion(start, points, speed, laser_W, kind, track=None, *, duration=None, length=None):
    xyz=tuple(tuple(float(x) for x in point) for point in points)
    if len(xyz)>1:
        distance=float(np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum()) if length is None else length
        if duration is None:
            require(math.isfinite(speed) and speed>0,"Provide a positive motion speed")
            duration=Fraction(str(distance/speed)).limit_denominator(10**12)
        else:
            require(duration>0,"Spatial motion needs positive duration")
            implied=distance/float(duration)
            require(speed==0 or math.isclose(speed,implied,rel_tol=1e-10),"Motion speed conflicts with its timed geometry")
            speed=implied
    else:
        require(duration is not None,"A stationary event needs its duration")
    return Motion(start,start+duration,xyz,float(speed),float(laser_W),kind,track)


def sampled_arc(start, end, i_m, j_m, clockwise, max_error_m):
    start,end=np.array(start,float),np.array(end,float)
    center=start[:2]+[i_m,j_m]
    initial=start[:2]-center
    target=end[:2]-center
    radius=float(np.linalg.norm(initial))
    require(radius>0 and math.isclose(np.linalg.norm(target),radius,abs_tol=1e-9,rel_tol=1e-5)
            and math.isfinite(max_error_m) and max_error_m>0,
            "G2/G3 requires a circular XY arc with radial closure and a positive chord-error bound")
    first=math.atan2(initial[1],initial[0])
    finish=math.atan2(target[1],target[0])
    sweep=((first-finish) if clockwise else (finish-first)) % math.tau
    if sweep<1e-12:
        sweep=math.tau
    # Sagitta = 2 R sin²(delta/4). Also keep each segment below a quadrant.
    max_angle=min(math.pi/2,4*math.asin(math.sqrt(min(1.,max_error_m/(2*radius)))))
    pieces=math.ceil(sweep/max_angle)
    require(1<=pieces<=100_000,"Arc subdivision exceeds the offline size limit")
    u=np.linspace(0.,1.,pieces+1)
    a=first+(-1 if clockwise else 1)*sweep*u
    xyz=np.column_stack((center[0]+radius*np.cos(a),center[1]+radius*np.sin(a),start[2]+(end[2]-start[2])*u))
    xyz[0],xyz[-1]=start,end
    return xyz, math.hypot(radius*sweep,end[2]-start[2])


TOKEN=re.compile(r"([A-Z])([+-]?(?:\d+(?:\.\d*)?|\.\d+))")


def parse_gcode(text, tracks_by_line, *, tool_materials, chord_error_m, power_W_per_unit=1.):
    """Import modal Marlin-style geometry. Deposition is keyed by XYZ motion with +E."""
    require(math.isfinite(power_W_per_unit) and power_W_per_unit>0,"Specify the laser S-to-watt scale")
    absolute=True
    e_override=None
    units=.001
    pos=np.zeros(3)
    extruder=0.
    feed=None
    active_power=0.
    tool=0
    retraction={}
    t=Fraction(0)
    events=[]
    consumed=set()
    for line, raw in enumerate(text.splitlines(),1):
        cmd=re.sub(r"\([^()]*\)","",raw.split(";",1)[0]).replace(" ","").replace("\t","").upper()
        if not cmd:
            continue
        tokens=TOKEN.findall(cmd)
        require(tokens and "".join(k+v for k,v in tokens)==cmd,f"Unsupported G-code syntax at line {line}")
        label, number=tokens[0]
        require(label in "GMT" and number.isdigit(),f"Unsupported G-code command at line {line}")
        command=label+str(int(number))
        params={k:float(v) for k,v in tokens[1:]}
        require(len(params)==len(tokens)-1 and all(math.isfinite(v) for v in params.values()),
                f"Duplicate or nonfinite G-code value at line {line}")
        legal={"G0":"XYZEF","G1":"XYZEF","G2":"XYZEFIJ","G3":"XYZEFIJ",
               "G4":"PS","G17":"","G20":"","G21":"","G90":"","G91":"","G92":"E",
               "M3":"S","M5":"","M82":"","M83":""}
        require((command in legal and set(params)<=set(legal[command]))
                or (label=="T" and not params and int(number) in tool_materials),
                f"Unsupported G-code motion, parameters or tool at line {line}: {command}")
        event=None
        if command in {"G0","G1","G2","G3"}:
            if "F" in params:
                feed=params["F"]*units/60.
                require(feed>0,f"Nonpositive feed at line {line}")
            target=pos.copy()
            for i,axis in enumerate("XYZ"):
                if axis in params:
                    target[i]=params[axis]*units+(0. if absolute else pos[i])
            delta_E=0.
            if "E" in params:
                val=params["E"]*units
                delta_E=val-extruder if (absolute if e_override is None else e_override) else val
                extruder+=delta_E
            arc=command in {"G2","G3"}
            moving=arc or bool(np.any(target!=pos))
            debt=retraction.get(tool,0.)
            deposition_E=max(0.,delta_E-debt)
            retraction[tool]=max(0.,debt-delta_E)
            require(not (moving and debt>1e-12 and deposition_E>1e-12),
                    "Separate extrusion recovery from a depositing motion")
            deposited=moving and deposition_E>1e-12
            if deposited:
                require(command!="G0" and line in tracks_by_line and tool in tool_materials
                        and tracks_by_line[line].material==tool_materials[tool],
                        f"Positive extrusion requires matching track/layer/tool metadata at line {line}")
                consumed.add(line)
            if moving:
                require(feed is not None,f"Moving G-code lacks a feed at line {line}")
                points,length=sampled_arc(pos,target,params.get("I",0.)*units,params.get("J",0.)*units,
                                          command=="G2",chord_error_m) if arc else ((pos,target),None)
                event=make_motion(t,points,feed,active_power,"deposit" if deposited else "travel",
                                  tracks_by_line[line] if deposited else None,length=length)
                pos=target
            elif delta_E:
                require(feed is not None and active_power==0,"An extruder-only motion needs a known feed and laser off")
                event=make_motion(t,(pos,),feed,0.,"extruder",duration=Fraction(str(abs(delta_E)/feed)))
        elif command=="G4":
            require(len(params)==1,"Specify either P milliseconds or S seconds for a dwell")
            duration=Fraction(str(params.get("S",params.get("P",0.)/1000)))
            event=make_motion(t,(pos,),0.,active_power,"dwell",duration=duration)
        elif command in {"G90","G91"}:
            absolute=command=="G90"
            e_override=None
        elif command in {"M82","M83"}:
            e_override=command=="M82"
        elif command in {"G20","G21"}:
            if command=="G20":
                raise ValueError("This Marlin importer requires G21 millimetres")
            units=.001
        elif command=="G92":
            require(set(params)=={"E"},"Only extrusion-coordinate reset is supported")
            extruder=params["E"]*units
        elif command=="M3":
            require(set(params)=={"S"} and params["S"]>=0.,"M3 requires explicit nonnegative S")
            active_power=params["S"]*power_W_per_unit
        elif command=="M5":
            active_power=0.
        elif label=="T":
            require(active_power==0.,"Change material with the laser off")
            tool=int(number)
        if event is not None:
            events.append(replace(event,source_line=line))
            t=event.right_s
    require(set(tracks_by_line)==consumed,"Metadata must reference positive-extrusion spatial moves only")
    require(active_power==0.,"G-code must end with the laser off")
    return tuple(events)
