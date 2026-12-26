"""Fields and probes with explicit Cartesian and material frames and SI units."""

import csv
import json

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_platform_phase3.output import publish_json
from ansys_simulation_agent.apdl_platform_phase3.replay import atomic_npz
from ansys_simulation_agent.materials.orthotropic_composite import stress_vector_to_tensor


COMPONENTS = ("11", "22", "33", "12", "23", "13")
STRAINS = ("kinematic_strain", "reference_strain", "total_strain", "elastic_strain",
           "thermal_strain", "chemical_strain")


def warpage(coordinates, displacement):
    """Use unmoved XY abscissae and detrend the top-face out-of-plane displacement."""
    xy = coordinates[:,:2] - coordinates[:,:2].mean(axis=0)
    z = displacement[:,2]
    design = np.c_[np.ones(len(xy)), xy]
    if np.linalg.matrix_rank(design) < 3:
        return None
    detrended = z - design @ np.linalg.lstsq(design, z, rcond=None)[0]
    scale = np.ptp(xy, axis=0)
    x, y = (xy/scale).T
    quad = np.c_[design, x*x, x*y, y*y]
    curvature = None
    if np.linalg.matrix_rank(quad) == 6:
        coefficients = np.linalg.lstsq(quad, z, rcond=None)[0][-3:]
        curvature = [float(v) for v in coefficients*np.array([2/scale[0]**2, 1/np.prod(scale), 2/scale[1]**2])]
    return {"detrended_z_peak_to_peak_m": float(np.ptp(detrended)), "small_slope_curvature_xx_xy_yy_1_m": curvature,
            "detrended_z_m": detrended}


def fields(engine, response):
    mesh, live = engine.mesh, response.mechanical_active
    selected = np.flatnonzero(live)
    sigma_local = np.full_like(response.stress_Pa, np.nan)
    principal = np.full(response.stress_Pa.shape[:-1] + (3,), np.nan)
    strain_local = {key: np.full_like(response.elastic_strain, np.nan) for key in STRAINS}
    for e in selected:
        transform = engine._transform(e)
        sigma_local[e] = np.linalg.solve(transform.T, response.stress_Pa[e].T).T
        principal[e] = np.linalg.eigvalsh(np.stack([stress_vector_to_tensor(s) for s in response.stress_Pa[e]]))
        for key in STRAINS:
            strain_local[key][e] = getattr(response,key)[e] @ transform.T
    present = engine._nodes(live)
    force_mask = np.zeros(response.reaction_N.shape, dtype=bool)
    force_mask.ravel()[list(response.fixed)] = True
    support_forces = np.where(force_mask, response.reaction_N, 0.)
    u = np.where(present[:,None], response.displacement_m, np.nan)
    return dict(node_ids=mesh.node_ids, node_xyz_m=mesh.node_xyz_m, element_ids=mesh.element_ids,
                element_node_ids=mesh.node_ids[mesh.connectivity], region=mesh.regions,
                material_id=mesh.material_ids, material_axes_columns_global=mesh.axes,
                first_active_step=mesh.first_active_step, gauss_natural=engine.points.local,
                gauss_xyz_m=engine.points.xyz_m, gauss_volume_m3=engine.points.volume_m3,
                mechanical_active=live, structural_node_present=present, displacement_m=u,
                displacement_norm_m=np.linalg.norm(u, axis=1), support_reaction_N=support_forces,
                support_mask=force_mask, temperature_at_points_K=response.temperature_at_points_K,
                alpha_mechanical=response.effective_alpha, stress_global_Pa=response.stress_Pa,
                stress_material_Pa=sigma_local, principal_ascending_Pa=principal,
                **{key+"_global": getattr(response,key) for key in STRAINS},
                **{key+"_material": value for key,value in strain_local.items()})


def summary(engine, response, data):
    live, present = data["mechanical_active"], data["structural_node_present"]
    weights = engine.points.volume_m3[live]
    pressure = data["stress_material_Pa"][live]
    reactions = data["support_reaction_N"]
    metrics = {"physical_step": response.step, "physical_time_s": str(response.time_s), "role": response.role,
               "load_bearing_elements": int(live.sum()), "maximum_displacement_m": None, "warpage": None,
               "max_abs_material_stress_Pa": None, "mean_material_stress_Pa": None,
               "reaction_resultant_N": reactions.sum(axis=0).tolist(),
               "reaction_moment_origin_Nm": np.cross(engine.mesh.node_xyz_m, reactions).sum(axis=0).tolist(),
               "free_equilibrium_residual_N": response.free_residual_N}
    if len(pressure):
        metrics["maximum_displacement_m"] = float(np.nanmax(data["displacement_norm_m"]))
        metrics["max_abs_material_stress_Pa"] = np.max(np.abs(pressure),axis=(0,1)).tolist()
        metrics["mean_material_stress_Pa"] = (np.einsum("ep,epc->c", weights, pressure)/weights.sum()).tolist()
        xyz = engine.mesh.node_xyz_m
        face = present & (xyz[:,2] == xyz[present,2].max())
        fit = warpage(xyz[face], data["displacement_m"][face])
        if fit is not None:
            metrics["warpage"] = {k: v for k, v in fit.items() if k != "detrended_z_m"}
    return metrics


def export(directory, engine, response, joint_frame, name):
    directory.mkdir(exist_ok=True, parents=True)
    data = fields(engine, response)
    pin = atomic_npz(directory/(name+".npz"), **data, accepted_alpha=joint_frame.alpha,
                     accepted_alpha_rate_s_inv=joint_frame.alpha_rate_s_inv,
                     thermal_active=joint_frame.active, thermal_birth_step=joint_frame.born_step,
                     physical_time_s=str(response.time_s))
    review = {**summary(engine,response,data), "solver": "INDEPENDENT_GAUSS8_HEX8",
              "thermochemical_commit_sha256": joint_frame.joint_sha256, "fields_sha256": pin,
              "field_location": "Displacement and reactions at nodes. Stress and strain at Gauss8 without extrapolation.",
              "strain_semantics": "Total strain relative to stress formation. Kinematic = total + reference.",
              "components": list(COMPONENTS), "shear": "Engineering strain; physical stress",
              "axes": "Right-handed columns in global Cartesian coordinates", "units": "m, N, Pa, K, s"}
    publish_json(directory/(name+".json"), review)
    return review


def write_probes(path, engine, responses, probes):
    """An interface pair uses two (element, Gauss point) identifiers even for shared nodes."""
    element = {int(v): i for i,v in enumerate(engine.mesh.element_ids)}
    require(all(eid in element and type(q) is int and 1 <= q <= 8 for eid, q in probes),
            "A material probe requires an existing element ID and Gauss point in 1..8")
    with path.open("x", encoding="utf-8", newline="") as stream:
        csvout = csv.writer(stream)
        csvout.writerow(("step","exact_time_s","role","element_id","point_id","region","active","T_K","alpha",
                         *(f"material_S{k}_Pa" for k in COMPONENTS),
                         *(f"material_{key}_{k}" for key in STRAINS for k in COMPONENTS)))
        for response in responses:
            d = fields(engine,response)
            for eid, q in probes:
                e, p = element[eid],q-1
                csvout.writerow((response.step,str(response.time_s),response.role,eid,q,engine.mesh.regions[e],
                                 bool(response.mechanical_active[e]),response.temperature_at_points_K[e,p],
                                 response.effective_alpha[e,p],*d["stress_material_Pa"][e,p],
                                 *(value for key in STRAINS for value in d[key+"_material"][e,p])))
