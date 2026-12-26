"""Stream scalar summaries and fixed-point histories alongside selected material fields."""

from contextlib import closing
import csv
import json
import math
from pathlib import Path
import tomllib

import numpy as np

from .history import require
from .integrate import Controls
from .replay import CureReplay, Projection, atomic_npz


def publish_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def scalar(value):
    return float(value) if math.isfinite(value) else None


def load_probes(path, projection):
    if not path:
        return {}
    requests = tomllib.loads(Path(path).read_text(encoding="utf-8"))["probe"]
    probes = {}
    for raw in requests:
        name = raw["name"]
        require(isinstance(name, str) and name.strip() and name not in probes, "Use unique probe names")
        target = np.asarray(raw["xyz_mm"], dtype=float) * 1e-3
        require(target.shape == (3,) and np.isfinite(target).all(), f"Invalid probe coordinates: {name}")
        mask = projection.regions == raw["region"]
        members = np.flatnonzero(mask)
        require(len(members), f"Probe does not match a selected material region: {name}")
        errors = np.linalg.norm(projection.xyz_m[members] - target[None, None, :], axis=-1)
        row, point = np.unravel_index(errors.argmin(), errors.shape)
        probes[name] = int(members[row]), int(point), target
    return probes


def publish_field(path, replay, frame, data):
    points = replay.points
    return atomic_npz(
        path, physical_step=np.int64(frame.step), exact_time_s=str(frame.right_s),
        exact_dt_s=str(frame.right_s-frame.left_s), classification=replay.card.classification,
        thermal_archive_sha256=replay.contract["thermal_archive_sha256"], material_card_sha256=replay.card.sha256,
        material_id=points.material_ids, region=points.regions, element_id=points.element_ids,
        ordered_node_ids=points.mesh.node_ids[points.conn], material_axes_global=points.axes,
        active=data["active"], reacting=replay.reactive, xyz_m=points.xyz_m,
        point_local_xyz=points.local, first_active_step=points.first_active_step,
        temperature_K=np.where(data["active"][:, None], data["temperature_K"], np.nan),
        alpha=replay.alpha, cure_rate_s_inv=data["cure_rate_s_inv"],
        reaction_heat_rate_W_m3=data["reaction_heat_rate_W_m3"], point_volume_m3=points.volume_m3,
    )


def peak(replay, values, step):
    if not np.isfinite(values).any():
        return None
    element, point = np.unravel_index(np.nanargmax(values), values.shape)
    return {"step": step, "time_s": float(replay.time_s), "value": float(values[element, point]),
            "element_id": int(replay.points.element_ids[element]), "point": int(point),
            "xyz_m": replay.points.xyz_m[element, point].tolist()}


def run_archive(source, card, output, *, mapping="centroid", elements=None, probes_file=None,
                controls=Controls(), resume=None, until=None, probe_sensitivity=False):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    main = CureReplay(Projection(source.mesh, mapping, elements), card, source.identity, controls)
    points = main.points
    probes = load_probes(probes_file, points)
    if resume:
        main.restore(*resume, exact_dt_s=source.dt, last_step=source.steps - 1)
    start = main.completed + 1
    until = source.steps if until is None else until
    require(start <= until <= source.steps, "Invalid requested thermal replay window")
    meta = {name: {"element_id": int(points.element_ids[row]), "point": point,
                   "region": str(points.regions[row]), "requested_xyz_m": target.tolist(),
                   "actual_xyz_m": points.xyz_m[row, point].tolist(),
                   "birth_step": int(points.first_active_step[row]),
                   "first_active_interval_start_s": str(max(0, int(points.first_active_step[row])-1) * source.dt),
                   "first_output_since_birth_s": str(int(points.first_active_step[row]) * source.dt)}
            for name, (row, point, target) in probes.items()}
    variants = {}
    if probe_sensitivity:
        require(mapping == "centroid" and start == 1 and probes,
                "Probe sensitivity requires centroid replay, fixed probes and the initial state")
        ids = sorted({row["element_id"] for row in meta.values()})
        variants["fine_integrator"] = CureReplay(
            Projection(source.mesh, "centroid", ids), card, source.identity,
            Controls(controls.max_substep_s / 4, controls.abs_alpha / 10, controls.rel_alpha / 10))
        variants["gauss8"] = CureReplay(Projection(source.mesh, "gauss8", ids), card, source.identity, controls)
    variant_rows = {key: {int(eid): row for row, eid in enumerate(replay.points.element_ids)}
                    for key, replay in variants.items()}

    summary_fields = ("step", "time_s", "exact_time_s", "active_elements", "new_elements",
                      "reacting_elements", "alpha_max", "alpha_mean_volume", "alpha_mean_by_region",
                      "rate_max_s_inv", "max_local_alpha_error", "shortest_substep_s",
                      "step_reaction_heat_J", "cumulative_reaction_heat_J")
    probe_fields = ("step", "time_s", "probe", "element_id", "active", "birth_step", "T_C", "seed_C",
                    "alpha", "alpha_rate_s_inv", "fine_integrator_alpha", "gauss8_volume_mean_alpha",
                    "gauss8_min_alpha", "gauss8_max_alpha", "gauss8_min_T_C", "gauss8_max_T_C")
    any_heat_model = any(binding.heat is not None for _, binding in main.bindings.values())
    fields = {}
    snapshot_steps = {1, source.steps // 4, source.steps // 2, 3 * source.steps // 4, until}
    the_peak = rate_peak = None
    shortest_step = math.inf
    with ((out / "CURE_TIMELINE.csv").open("x", encoding="utf-8", newline="") as timeline,
          (out / "FIXED_MATERIAL_PROBES.csv").open("x", encoding="utf-8", newline="") as traces):
        ts, pts = csv.DictWriter(timeline, summary_fields), csv.DictWriter(traces, probe_fields)
        ts.writeheader()
        pts.writeheader()
        with closing(source.frames(start=start, stop=until)) as sequence:
            for frame in sequence:
                step = frame.step
                data = main.commit(frame)
                local = {name: replay.commit(frame) for name, replay in variants.items()}
                active = data["active"]
                reacting = active & main.reactive
                alpha_peak = peak(main, main.alpha, step)
                current_rate_peak = peak(main, data["cure_rate_s_inv"], step)
                if alpha_peak and (the_peak is None or alpha_peak["value"] > the_peak["value"]):
                    the_peak = alpha_peak
                if current_rate_peak and (rate_peak is None or current_rate_peak["value"] > rate_peak["value"]):
                    rate_peak = current_rate_peak
                shortest_step = min(shortest_step, data["shortest_substep_s"])
                # Collapse each region with physical point volumes, including an explicit empty state.
                means = {}
                for region in np.unique(points.regions):
                    selected = reacting & (points.regions == region)
                    means[str(region)] = (float(np.average(main.alpha[selected], weights=points.volume_m3[selected]))
                                          if selected.any() else None)
                ts.writerow({"step": step, "time_s": float(main.time_s), "exact_time_s": str(main.time_s),
                             "active_elements": int(active.sum()), "new_elements": int((points.first_active_step == step).sum()),
                             "reacting_elements": int(reacting.sum()),
                             "alpha_max": alpha_peak["value"] if alpha_peak else None,
                             "alpha_mean_volume": (float(np.average(main.alpha[reacting], weights=points.volume_m3[reacting]))
                                                   if reacting.any() else None),
                             "alpha_mean_by_region": json.dumps(means, allow_nan=False),
                             "rate_max_s_inv": current_rate_peak["value"] if current_rate_peak else None,
                             "max_local_alpha_error": data["max_local_alpha_error"],
                             "shortest_substep_s": data["shortest_substep_s"],
                             "step_reaction_heat_J": data["step_reaction_heat_J"] if any_heat_model else None,
                             "cumulative_reaction_heat_J": main.total_heat_J if any_heat_model else None})
                for name, (row, point, _) in probes.items():
                    eid = int(points.element_ids[row])
                    values = {"step": step, "time_s": float(main.time_s), "probe": name, "element_id": eid,
                              "active": bool(active[row]), "birth_step": int(points.first_active_step[row])}
                    if active[row]:
                        values |= {"T_C": data["temperature_K"][row, point] - 273.15,
                                   "seed_C": data["seed_K"][row, point] - 273.15,
                                   "alpha": scalar(main.alpha[row, point]),
                                   "alpha_rate_s_inv": scalar(data["cure_rate_s_inv"][row, point])}
                        if variants:
                            gauss = variants["gauss8"]
                            gr = variant_rows["gauss8"][eid]
                            alpha = gauss.alpha[gr]
                            temp = local["gauss8"]["temperature_K"][gr] - 273.15
                            values |= {
                                "fine_integrator_alpha": scalar(variants["fine_integrator"].alpha[
                                    variant_rows["fine_integrator"][eid], 0]),
                                "gauss8_volume_mean_alpha": scalar(np.average(alpha, weights=gauss.points.volume_m3[gr])),
                                "gauss8_min_alpha": scalar(alpha.min()), "gauss8_max_alpha": scalar(alpha.max()),
                                "gauss8_min_T_C": float(temp.min()), "gauss8_max_T_C": float(temp.max()),
                            }
                    pts.writerow(values)
                if step in snapshot_steps:
                    field = out / f"MATERIAL_FIELD_{step:04d}.npz"
                    fields[field.name] = publish_field(field, main, frame, data)
                if step == start or step % 256 == 0 or step == until:
                    print(f"{out.name}: {step}/{until} physical steps integrated", flush=True)
    checkpoint = out / f"CURE_STATE_{until:04d}.npz"
    checkpoint_sha = main.save(checkpoint)
    receipt = {"classification": card.classification, "card_name": card.name, "formulation": card.formulation,
               "batch": card.batch, "card_source": card.source, "source_role": source.record.get("role"),
               "contract": main.contract, "starting_step": start, "ending_step": main.completed,
               "duration_exact_s": str(main.time_s), "step_count": main.completed - start + 1,
               "max_local_alpha_error_estimate": main.max_local_error, "min_internal_step_s": shortest_step,
               "final_volume_mean_alpha_by_region": means, "peak_alpha": the_peak, "peak_cure_rate_s_inv": rate_peak,
               "checkpoint": {"path": checkpoint.name, "sha256": checkpoint_sha}, "field_SHA256": fields,
               "fixed_probes": meta, "diagnostic_reaction_heat_J": main.total_heat_J if any_heat_model else None,
               "thermal_feedback": False, "native_launches": 0, "sampled_probes": bool(probes),
               "probe_diagnostics": list(variants), "thermal_input_complete": until == source.steps}
    publish_json(out / "CURE_REPLAY.json", receipt)
    return receipt
