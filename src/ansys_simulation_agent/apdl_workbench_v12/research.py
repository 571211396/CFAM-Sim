"""Independent, source-pinned research variants and offline reference windows."""

from copy import deepcopy
import csv
from fractions import Fraction
from math import isfinite
from pathlib import Path

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file
from ansys_simulation_agent.apdl_platform_phase4.checkpoint import identity
from ansys_simulation_agent.apdl_platform_phase6.cases import declared_motion
from ansys_simulation_agent.apdl_workbench import project, results, visual
from ansys_simulation_agent.apdl_workbench_v11 import research as small
from ansys_simulation_agent.apdl_workbench_v11 import result_access

from . import laser_workflow, model, native_results


def positive(x):
    require(type(x) in (float,int) and isfinite(x) and x > 0, "Scan factor must be finite and positive")
    return x


def transform(original, spec):
    additions = {"width_factor","layer_wait_s","head_materials","speed_factor"}
    base = {k:v for k,v in spec.items() if k not in additions}
    spatial_factors = {k:base.pop(k) for k in ("spacing_y_factor","layer_scale") if k in base}
    normal = deepcopy(original)
    require(normal["path"]["format"] == "events_si", "Normalize path events before scanning")
    events = normal["path"]["events"]
    if any("until_s" in event for event in events):
        for event,motion in zip(events,tuple(declared_motion(events)),strict=True):
            if "until_s" in event:
                event.pop("until_s")
                event["duration_s"] = str(motion.right_s-motion.left_s)
    out = small.transform(normal,base)
    route = out["path"]["events"]
    if spatial_factors:
        geometry = out["geometry"]
        raw = model.axes_of(geometry)
        factors = np.array([1.,positive(spatial_factors.get("spacing_y_factor",1.)),
                           positive(spatial_factors.get("layer_scale",1.))])
        origin = np.array([a[0] for a in raw])
        out["geometry"] = {"axes_m":{key:(origin[i]+(axis-origin[i])*factors[i]).tolist()
                                     for i,(key,axis) in enumerate(zip("xyz",raw,strict=True))}}
        for event in route:
            raw = np.asarray(event["points_m"])
            xyz = origin+(raw-origin)*factors
            if len(raw) > 1 and "duration_s" in event:
                before = float(np.linalg.norm(np.diff(raw,axis=0),axis=1).sum())
                after = float(np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum())
                event["duration_s"] = str(Fraction(event["duration_s"])*Fraction(str(after/before)))
            event["points_m"] = xyz.tolist()
        for entry in out["existing"]:
            edge = entry["xy_bounds_m"]
            edge[2:4] = (origin[1]+(np.asarray(edge[2:4])-origin[1])*factors[1]).tolist()
        for beam in out.get("laser_system",{}).get("sources",[]):
            target = beam.get("surface",{})
            if target.get("type") == "FIXED_TOP_Z":
                require(factors[2] == 1, "Supply an explicit repositioned optical target after changing layer thickness")
    if "width_factor" in spec:
        for event in route:
            if event["kind"] == "deposit":
                event["width_m"] *= positive(spec["width_factor"])
    if "speed_factor" in spec:
        factor = positive(spec["speed_factor"])
        for event in route:
            if event["kind"] == "deposit":
                event["speed_m_s"] = event.get("speed_m_s",0.)*factor
                if "duration_s" in event:
                    event["duration_s"] = str(Fraction(event["duration_s"])/Fraction(str(factor)))
    if "head_materials" in spec:
        heads = {h["id"]:h for h in out.get("laser_system",{}).get("heads",[])}
        cards = {m["id"]:m for m in out["materials"]}
        require(set(spec["head_materials"]) <= heads.keys(), "Unknown scanning head")
        for head,mid in spec["head_materials"].items():
            require(mid in cards, "Unknown head material")
            row = heads[head]
            row["material"] = mid
            row["deposition_temperature_K"] = cards[mid]["thermal"]["birth_K"]
            for event in route:
                if event["kind"] == "deposit":
                    if event.get("head_id") == head:
                        event["material"] = mid
                    elif event.get("head_id") is None:
                        event.pop("material",None)
    if "layer_wait_s" in spec:
        dwell = Fraction(str(spec["layer_wait_s"]))
        require(dwell > 0, "Interlayer waiting must be positive")
        expanded = []
        previous = None
        for event in route:
            if event["kind"] == "deposit":
                if previous is not None and event["layer"] != previous:
                    expanded.append({"kind":"dwell","duration_s":str(dwell),"points_m":[event["points_m"][0]],
                                     "laser_W":0.,"head_id":None})
                previous = event["layer"]
            expanded.append(event)
        out["path"]["events"] = expanded
    if set(spec)-{"name"}:
        out["solver"].pop("checkpoint_steps",None)
    return out


def scan(source, specs, target):
    source = Path(source).resolve(strict=True)
    if isinstance(specs,list) and specs and all(isinstance(row,dict) and "beams" in row for row in specs):
        doc = laser_workflow.editable_document(project.read_project(source))
        return laser_workflow.save_study(doc,source.parent,specs,target,origin=source)
    if project.load_json(source).get("schema") == "APDL_WORKBENCH_PRODUCTION_V11":
        from ansys_simulation_agent.apdl_workbench_v11 import production

        require(isinstance(specs,list) and bool(specs) and all(set(row) == {"case"} for row in specs)
                and len({row["case"] for row in specs}) == len(specs),
                "Frozen production comparison accepts only independent signed case keys")
        out = project.output_directory(target)
        out.mkdir(parents=True,exist_ok=False)
        cases = []
        for row in specs:
            key = row["case"]
            p = production.make_project(key,out/f"{key}.apdl.json")
            plan = out/f"{key}_PLAN.json"
            summary = production.plan(p,plan)
            cases.append({"case":key,"project":str(p),"project_sha256":sha_file(p),"plan":str(plan),
                          "result_provenance":"EXISTING_SIGNED_ARCHIVE","archived_scientific_state":summary["scientific_status_original"]})
    else:
        require(isinstance(specs,list) and 1 <= len(specs) <= 50 and len({r["name"] for r in specs}) == len(specs),
                "Use one to fifty distinctly named variants")
        doc = deepcopy(project.read_project(source))
        require(doc.get("path",{}).get("format") == "events_si", "Review and convert the route to canonical SI events first")
        compiled = model.compile_document(doc,source.parent)
        require(compiled[1] is not None, "Close the real process and material inputs before a scientific scan")
        doc["materials"] = deepcopy(list(project.material_cards(doc,source.parent).values()))
        for card in doc["materials"]:
            for item in card.get("cure",{}).get("law",{}).get("fit",{}).values():
                if isinstance(item,dict) and "path" in item:
                    item["path"] = str((source.parent/item["path"]).resolve(strict=True))
        for item in doc.get("baseline_evidence",[]):
            item["path"] = str((source.parent/item["path"]).resolve(strict=True))
        out = project.output_directory(target)
        out.mkdir(parents=True,exist_ok=False)
        cases = []
        for spec in specs:
            clone = transform(doc,spec)
            clone["scan_provenance"] = {"base":str(source),"sha256":sha_file(source),"parameters":spec,
                                       "device_path_unchanged":False if doc.get("device_provenance") else None}
            if clone.get("device_provenance"):
                clone["geometry_review"] = {"unresolved":["Revalidate the modified device geometry and process against its physical source"]}
            name = clone["project_id"]
            p = project.save_project(out/name/(name+".apdl.json"),clone)
            row = {"project":str(p),"source_hash":sha_file(source),"case_sha256":sha_file(p),
                   "results_directory":str(p.parent/"results"),
                   "materials_sha256":project.identity(clone["materials"]),"path_sha256":project.identity(clone["path"])}
            try:
                body = model.plan(clone,model.compile_document(clone,p.parent))
                project.write_exclusive(p.parent/"PLAN.json",body)
                row.update(status=body["status"],plan=str(p.parent/"PLAN.json"))
            except (ValueError, KeyError, TypeError) as exc:
                row.update(status="BLOCKED_CONFIGURATION",detail=str(exc))
            cases.append(row)
    result = {"base":str(source),"base_sha256":sha_file(source),"cases":cases,"native_starts":0}
    project.write_exclusive(out/"SCAN_PLAN.json",result)
    return result


def reference(path, target, *, last=None, backend=None):
    """Run an unbroken bounded reference from t=0 and retain field/energy evidence."""
    p = Path(path).resolve(strict=True)
    doc = project.read_project(p)
    process, case, route, _, _ = model.compile_document(doc,p.parent,backend)
    require(case is not None and doc["mode"] != "STEADY_THERMAL", "This transient reference needs validated material input")
    end = len(process.intervals) if last is None else int(last)
    require(1 <= end <= len(process.intervals)
            and end*len(process.mesh.element_ids) <= model.SPARSE_CELL_STEPS, "Reference window exceeds Offline Workbench limits")
    out = project.output_directory(target)
    out.mkdir(parents=True,exist_ok=False)
    coupler = case.coupler(sha_file(p))
    contract = case.contract(coupler,sha_file(p),{"workbench_v12_reference":sha_file(Path(__file__))})
    state = coupler.initial(np.full(len(case.definition.node_ids),case.start_temperature),identity(contract))
    rows = []
    values, alpha, hgen = [], [], []
    for frame in process.intervals[:end]:
        seed = case.physics.seed(state.temperature_K,state.active,frame)
        prepared = coupler.prepare(state,frame.right_s,seed,frame.active)
        solve = case.physics.prepare(frame,state.temperature_K,seed)
        accepted = coupler.advance(prepared,lambda _step,q,_trial:solve(q))
        state = accepted.state
        case.require_temperature_domain(state.temperature_K,frame.active)
        rows.append({"step":frame.index,"right_s":str(frame.right_s),"energy_J":vars(accepted.energy_increment),
                     "born":case.definition.element_ids[frame.born].tolist()})
        values.append(state.temperature_K)
        alpha.append(state.alpha)
        hgen.append(accepted.mapped_hgen_W_m3)
    np.savez_compressed(out/"REFERENCE_FIELDS.npz",temperature_K=np.stack(values),alpha=np.stack(alpha),
                      hgen_W_m3=np.stack(hgen),node_ids=case.definition.node_ids,element_ids=case.definition.element_ids,
                      first_active_step=case.definition.first_active_step)
    summary = {"source":"INDEPENDENT_OFFLINE_HEX8","reference_backend":route,"steps":end,"reached_s":rows[-1]["right_s"],
               "mesh_sha256":case.definition.fingerprint(),"parent_contract":identity(contract),
               "cumulative_energy_J":vars(state.ledger),"clock":rows,"passport_sha256":sha_file(p),"native_starts":0}
    project.write_exclusive(out/"REFERENCE.json",summary)
    return summary


def compare_runs(manifest,target,*,probe_mm=None,material=None):
    manifest = Path(manifest).resolve(strict=True)
    entries = project.load_json(manifest)
    allowed = {"label","archive","candidate","evidence_root","index_sha256"}
    require(isinstance(entries,list) and 2 <= len(entries) <= 16
            and all(set(row) <= allowed and row.get("label") for row in entries)
            and len(set(r["label"] for r in entries)) == len(entries), "Choose two to sixteen labelled run sources")
    coords = None if probe_mm is None else np.asarray(probe_mm)/1000
    require(coords is None or (coords.shape == (3,) and np.isfinite(coords).all()), "Use one finite probe XYZ")
    summaries = {}
    for item in entries:
        if "archive" in item:
            require(set(item) == {"label","archive"}, "An archive key cannot be combined with a native run path")
            dataset = result_access.Frames(results.open_dataset(item["archive"]))
        else:
            require({"candidate","evidence_root","index_sha256"} <= set(item), "A native source needs its independent index SHA")
            dataset = native_results.open_native(manifest.parent/item["candidate"],manifest.parent/item["evidence_root"],
                                                 item["index_sha256"])
        try:
            summaries[item["label"]] = small.summarize_history(dataset,probe_xyz_m=coords,probe_material=material)
        finally:
            dataset.close()
    fields = ("temperature","alpha","hgen","fibre","warpage","U")
    rows = []
    for label,summary in summaries.items():
        for frame in summary.get("steps",[]):
            for field in fields:
                if field in frame:
                    item = frame[field]
                    rows.append({"case":label,"event":frame["event"],"time_exact_s":frame["time_s"],"field":field,
                                 "unit":item.get("unit"),"min":item.get("min"),"max":item.get("max"),
                                 "absolute_peak":item.get("absolute_peak"),"fixed_material_point":item.get("fixed_point"),
                                 "frame_sha256":frame["field_sha256"]})
    out = project.output_directory(target)
    out.mkdir(parents=True,exist_ok=False)
    if rows:
        with (out/"HISTORY.csv").open("x",encoding="utf-8-sig",newline="") as stream:
            tab = csv.DictWriter(stream,fieldnames=list(rows[0]))
            tab.writeheader()
            for r in rows:
                point = r["fixed_material_point"]
                tab.writerow(r | {"fixed_material_point":project.encoded(point).decode("utf-8").strip() if point else None})
        from matplotlib.figure import Figure

        for field in fields:
            traces = []
            units = {r["unit"] for r in rows if r["field"] == field and r["absolute_peak"] is not None}
            if len(units) != 1:
                continue
            for label in summaries:
                curve = [r for r in rows if r["case"] == label and r["field"] == field and r["absolute_peak"] is not None]
                if curve:
                    values = np.array([r["max"] if field == "temperature" else r["absolute_peak"] for r in curve])
                    values,unit = visual.display_scale(values,next(iter(units)))
                    traces.append((label,[float(Fraction(r["time_exact_s"])) for r in curve],values))
            if len(traces) >= 2:
                fig = Figure(figsize=(7.3,4.5))
                visual.draw_traces(fig,traces,"Physical time (s)",f"{field} peak ({unit})")
                fig.savefig(out/f"{field}_PEAK.png",dpi=200)
    summary = {"source_manifest":str(manifest),"manifest_sha256":sha_file(manifest),"cases":summaries,
               "overlay_basis":"physical_time with separate event IDs; no resampling between independent meshes",
               "native_starts":0}
    project.write_exclusive(out/"COMPARISON.json",summary)
    return summary
