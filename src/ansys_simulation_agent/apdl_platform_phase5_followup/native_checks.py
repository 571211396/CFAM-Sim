"""Scientific result gates for the three Phase 5 successor cases."""

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_platform_phase5.native import (
    TOLERANCE, compare_apdl, legacy_apdl, mesh_for_apdl, stage_for_apdl,
)
from .equivalence import PAIR_LIMITS


def compare_stage(raw, mesh, row, reference, number):
    kind = row["comparison"]
    if kind != "LAMINATE":
        fields, errors = compare_apdl(raw, mesh, row, reference, number)
        if kind == "R2_ELASTIC_RECONSTRUCTION":
            measured = (fields.u, fields.stress, fields.elastic, fields.reactions)
            names = ("u", "stress", "elastic", "reaction")
            pair = {label: float(np.max(np.abs(value - reference[f"source_{name}_{number}"])))
                    for label, name, value in zip(PAIR_LIMITS, names, measured, strict=True)}
            require(all(pair[key] <= limit for key, limit in PAIR_LIMITS.items()),
                    f"Recovered fields differ from the continuous R2 stage: {pair}")
            errors["continuous_R2_max_abs"] = pair
        if kind == "SUBCELL_MIDPOINT":
            sxx = fields.stress[:, 0]
            compliance = reference["axial_compliance_Pa_inv"]
            energy = float(.5 * np.dot(sxx**2 * compliance, mesh.volume_m3))
            analytical = row["stationary_reference"]
            right = mesh.node_xyz_m[:, 0] == mesh.node_xyz_m[:, 0].max()
            force = float(fields.reactions[right, 0].sum())
            require(abs(energy-analytical["elastic_energy_J"])
                    <= analytical["energy_tolerance_J"]
                    and abs(force-analytical["end_reaction_N"]) <= TOLERANCE["reaction_resultant_N"],
                    "The subcell model violates its elastic energy or axial force reference")
            errors["subcell"] = {"elastic_energy_J": energy, "end_reaction_N": force,
                                "continuum_end_reaction_difference_N":
                                    force-analytical["continuum_end_reaction_N"]}
        return fields, errors
    return laminate(raw, mesh, row, reference, number)


def laminate(raw, mesh, row, reference, number):
    stage = stage_for_apdl(np.asarray(row["active"]), {int(k):v for k,v in row["fixed"].items()})
    fields = legacy_apdl().readback(raw, mesh_for_apdl(mesh), stage)
    resultant = float(np.max(np.abs(fields.reactions.sum(axis=0))))
    moment = float(np.max(np.abs(np.cross(mesh.node_xyz_m, fields.reactions).sum(axis=0))))
    require(resultant <= TOLERANCE["reaction_resultant_N"] and moment <= TOLERANCE["reaction_moment_Nm"],
            "The native laminate does not satisfy static force and moment balance")
    errors = {"reaction_resultant_N": resultant, "reaction_moment_Nm": moment}
    errors["independent_HEX8_max_abs"] = {
        name: float(np.max(np.abs(data-reference[f"{key}_{number}"])))
        for name, data, key in (("displacement_m",fields.u,"u"),("stress_Pa",fields.stress,"stress"),
                                ("elastic_strain",fields.elastic,"elastic"),("reaction_N",fields.reactions,"reaction"))
    }
    errors["max_abs_support_reaction_N"] = float(np.max(np.abs(fields.reactions)))
    errors["peak_mean_element_stress_Pa"] = float(np.max(np.abs(fields.stress)))
    errors["max_displacement_m"] = float(np.linalg.norm(fields.u,axis=1).max())
    force_ref = float(np.max(np.abs(reference[f"reaction_{number}"])))
    if row["role"] == "BEFORE_RELEASE":
        # The fully clamped endpoint has no free displacement or strain interpolation.
        compare_apdl(raw, mesh, row, reference, number)
        require(abs(errors["max_abs_support_reaction_N"]-force_ref) <= TOLERANCE["reaction_N"],
                "Clamped reaction differs from the independent model")
        return fields, errors
    require(errors["max_abs_support_reaction_N"] <= TOLERANCE["reaction_resultant_N"],
            "Released laminate retains a support load")
    spec = row["beam_reference"]
    xyz = mesh.node_xyz_m
    length = float(np.ptp(xyz[:,0]))
    line = (xyz[:,2] == xyz[:,2].max()) & (xyz[:,1] == xyz[:,1].min())
    line &= (xyz[:,0] >= .25*length) & (xyz[:,0] <= .75*length)
    x = xyz[line,0]/length
    curvature = -2*np.polynomial.polynomial.polyfit(x, fields.u[line,2], 2)[2]/length**2
    relative = abs((curvature-spec["curvature_per_m"])/spec["curvature_per_m"])
    # ETABLE reports element means. Compare to the mean of the layer-theory
    # axial stress over the same volume, independently of RST extrapolation.
    cell_x = xyz[mesh.connectivity,0].mean(axis=1)
    central = (cell_x >= .28*length) & (cell_x <= .72*length)
    beam = reference[f"beam_mean_{number}"]
    stress_error = float(np.max(np.abs(fields.stress[central,0]-beam[central]))/spec["stress_scale_Pa"])
    require(relative <= spec["curvature_relative_limit"] and stress_error <= spec["central_Sxx_relative_limit"],
            f"Laminate theory gate failed: curvature={relative:.8g}, mean axial stress={stress_error:.8g}")
    errors.update({"curvature_per_m":float(curvature),"beam_curvature_relative_error":float(relative),
                   "beam_central_element_mean_Sxx_relative":stress_error})
    return fields, errors
