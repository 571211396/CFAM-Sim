"""Independent case generation and reproducible metrics for scientific comparisons."""

from copy import deepcopy
from fractions import Fraction
import math
from pathlib import Path

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file
from ansys_simulation_agent.apdl_workbench import native, project, results

from . import result_access, sources


def _positive(raw, key):
    value=raw[key]
    require(type(value) in (float,int) and math.isfinite(value) and value>0,f"{key} must be positive")
    return float(value)


def transform(doc, spec):
    """Apply explicitly recorded transforms to a new SI case."""
    fields={"name","speed_factor","laser_factor","spacing_y_factor","track_offsets_y_m","layer_scale","fibre_offset_deg",
            "track_materials","additional_cooling_s","release"}
    require(set(spec)<=fields and "name" in spec,"Unknown scan variable")
    out=deepcopy(doc)
    require(out["path"]["format"]=="events_si","A scan needs canonical SI events, not unresolved motion words")
    route=out["path"]["events"]
    geometry=out["geometry"]
    if "speed_factor" in spec:
        factor=_positive(spec,"speed_factor")
        for event in route:
            if event["kind"]=="deposit":
                event["speed_m_s"]*=factor
    if "laser_factor" in spec:
        factor=spec["laser_factor"]
        require(type(factor) in (float,int) and math.isfinite(factor) and factor>=0,"Invalid laser multiplier")
        if "laser_system" in out:
            for source in out["laser_system"]["sources"]:
                source["power"]["W"]*=factor
        else:
            for event in route:
                event["laser_W"]*=factor

    fy=_positive(spec,"spacing_y_factor") if "spacing_y_factor" in spec else 1.
    fz=_positive(spec,"layer_scale") if "layer_scale" in spec else 1.
    if fy!=1 or fz!=1:
        axes=project.axes_of(geometry)
        y0,z0=axes[1][0],axes[2][0]
        if "axes_m" in geometry:
            geometry["axes_m"]["y"]=[float(y0+(v-y0)*fy) for v in axes[1]]
            geometry["axes_m"]["z"]=[float(z0+(v-z0)*fz) for v in axes[2]]
        else:
            geometry["dimensions_m"][1]*=fy
            geometry["dimensions_m"][2]*=fz
            geometry["layer_thickness_m"]=[v*fz for v in geometry["layer_thickness_m"]]

        def scaled(point):
            x,y,z=point
            return [x,float(y0+(y-y0)*fy),float(z0+(z-z0)*fz)]

        for event in route:
            event["points_m"]=[scaled(p) for p in event["points_m"]]
        for shape in out["existing"]:
            x0,x1,my0,my1=shape["xy_bounds_m"]
            shape["xy_bounds_m"]=[x0,x1,float(y0+(my0-y0)*fy),float(y0+(my1-y0)*fy)]
        if "laser_system" in out:
            require(all(s.get("surface",{}).get("type")!="FIXED_TOP_Z" for s in out["laser_system"]["sources"]) or fz==1,
                    "Layer scaling requires new explicit fixed-plane beam targets")

    if "fibre_offset_deg" in spec:
        delta=spec["fibre_offset_deg"]
        require(type(delta) in (float,int) and math.isfinite(delta),"Invalid fibre orientation offset")
        for event in route:
            if event["kind"]=="deposit":
                angle=event.get("fiber_angle_deg")
                require(angle is not None,"Declare fixed base angles for a fibre rotation scan")
                event["fiber_angle_deg"]=angle+delta
    if "track_offsets_y_m" in spec:
        offsets=spec["track_offsets_y_m"]
        names={event["track"] for event in route if event["kind"]=="deposit"}
        require(set(offsets)<=names and all(type(x) in (int,float) and math.isfinite(x) for x in offsets.values()),
                "An offset needs a known deposition track and finite distance in metres")
        anchors={}
        for event in route:
            if event["kind"]=="deposit":
                delta=offsets.get(event["track"],0.)
                for x,y,z in event["points_m"]:
                    prior=anchors.setdefault((x,y,z),[x,y+delta,z])
                    require(prior==[x,y+delta,z],"Adjacent deposition endpoints would disconnect. Insert explicit travel first")
        for event in route:
            event["points_m"]=[anchors.get(tuple(point),point) for point in event["points_m"]]
    if "track_materials" in spec:
        require("laser_system" not in out,"Update the head material cards for a multi-head material scan")
        replacements=spec["track_materials"]
        tracks={event["track"] for event in route if event["kind"]=="deposit"}
        require(set(replacements)<=tracks,"Unknown deposition track in material variation")
        for event in route:
            if event["kind"]=="deposit" and event["track"] in replacements:
                event["material"]=replacements[event["track"]]

    if "additional_cooling_s" in spec:
        duration=Fraction(str(spec["additional_cooling_s"]))
        require(duration>0 and all(e["kind"]!="release" for e in route),"Cooling extension needs a case with no existing release event")
        route.append({"kind":"cool","points_m":[route[-1]["points_m"][-1]],"duration_s":str(duration),"laser_W":0.})
    if "release" in spec:
        require(type(spec["release"]) is bool,"Release selection must be boolean")
        if spec["release"] and all(e["kind"]!="release" for e in route):
            route.append({"kind":"release","points_m":[route[-1]["points_m"][-1]],"duration_s":"0","laser_W":0.})
        elif not spec["release"]:
            route[:]=[ e for e in route if e["kind"]!="release" ]
    if set(spec)-{"name"}:
        out["solver"].pop("checkpoint_steps",None)
    out["results"]=[]
    out["project_id"]=project.project_id(spec["name"])
    out["title"]=doc.get("title",doc["project_id"])+" · "+spec["name"]
    return out


def scan(source,specs,output):
    source=Path(source).resolve(strict=True)
    base=native.snapshot(native.compile_project(source))
    require(isinstance(specs,list) and 0<len(specs)<=50 and len({s["name"] for s in specs})==len(specs),
            "Use one to fifty explicitly named variations")
    out=project.output_directory(output)
    out.mkdir(exist_ok=False,parents=True)
    rows=[]
    for spec in specs:
        doc=transform(base,spec)
        name=doc["project_id"]
        target=out/name
        target.mkdir()
        case=target/(name+".apdl.json")
        doc["scan_provenance"]={"base":str(source),"base_sha256":sha_file(source),"parameters":spec}
        project.save_project(case,doc)
        try:
            model=sources.compile_project(case) if "laser_system" in doc else native.compile_project(case)
            row={"status":"OFFLINE_PROCESS_VALIDATED","plan":native.summary(model)}
        except (ValueError,TypeError,KeyError) as error:
            row={"status":"BLOCKED_CONFIGURATION","error":str(error)}
        rows.append({"project":str(case),"project_sha256":sha_file(case),"results_directory":str(target/"results"),**row})
    suite={"source":str(source),"source_sha256":sha_file(source),"requested_native_starts":0,"cases":rows}
    project.write_exclusive(out/"SCAN_PLAN.json",suite)
    return suite


def summarize_history(history, *, probe_xyz_m=None, probe_material=None):
    """Use a bounded per-frame analysis for synthetic cases and the sealed BPR series for bulk comparisons."""
    if history.key.startswith("bpr"):
        recorded=history.record
        stats={"dataset":history.key,"source":"SEALED_PRODUCTION_LEDGER","sha256":recorded["series"]["sha256"],
               "roi_median_C":recorded["ROI_median_C"],"maximum_C":recorded["maximum_C"],
               "scientific_designation":recorded["role"],"independent_measurement":recorded["experimental_designation"]}
        if probe_xyz_m is not None:
            stats["sampled_temperature"]=[]
            for i in sorted({0,history.count//2,history.count-1}):
                stats["sampled_temperature"].append(results.probe(history.frame(i),"temperature",probe_xyz_m,probe_material))
        return stats
    wanted=("temperature","alpha","hgen","fibre","warpage","U")
    anchors={}
    if probe_xyz_m is not None:
        end=history.frame(history.count-1)
        for name in wanted:
            if name in end.fields:
                _,data,_,_=end.samples(name,probe_material)
                if np.isfinite(data).any():
                    anchors[name]=results.probe(result_access.field_provenance(end,name),name,probe_xyz_m,probe_material)
    frames=[]
    for i in range(history.count):
        frame=history.frame(i)
        metrics={"event":frame.event,"time_s":frame.time,"field_sha256":frame.source_sha256}
        for name in wanted:
            if name not in frame.fields:
                continue
            _,values,_,_=frame.samples(name,probe_material)
            if np.isfinite(values).any():
                abs_index=int(np.nanargmax(np.abs(values)))
                metrics[name]={"min":float(np.nanmin(values)),"max":float(np.nanmax(values)),
                               "absolute_peak":float(abs(values[abs_index])),"unit":frame.fields[name].unit}
                if name=="warpage":
                    metrics[name]["top_detrended_peak_to_peak"]=float(np.nanmax(values)-np.nanmin(values))
                if name in anchors:
                    metrics[name]["fixed_point"]=result_access.fixed_sample(frame,name,anchors[name],probe_material)
            elif name in anchors:
                metrics[name]={"fixed_point":result_access.fixed_sample(frame,name,anchors[name],probe_material)}
        cumulative=frame.metadata.get("cumulative")
        if cumulative:
            metrics["cumulative_energy_J"]=cumulative
        frames.append(metrics)
    return {"dataset":history.key,"source":history.metadata,"material_filter":probe_material,"steps":frames}
