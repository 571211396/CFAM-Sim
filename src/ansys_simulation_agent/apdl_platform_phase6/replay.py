"""Run a traceable offline temperature, Phase 4 cure and Phase 5 structure chain."""

from dataclasses import asdict
from hashlib import sha256

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_platform_phase3.material import Binding, Card, Law
from ansys_simulation_agent.apdl_platform_phase3.replay import Projection, atomic_npz
from ansys_simulation_agent.apdl_platform_phase4.checkpoint import identity
from ansys_simulation_agent.apdl_platform_phase4.engine import Coupler, Policy
from ansys_simulation_agent.apdl_platform_phase4.solids import hgen_input, load_energy_from_commands
from ansys_simulation_agent.apdl_platform_phase5.history import Increment
from ansys_simulation_agent.apdl_platform_phase5.mechanics import Mechanics, Schedule
from ansys_simulation_agent.apdl_platform_phase5_followup.fixtures import axial_card, material_library
from ansys_simulation_agent.cure.kinetics import ArrheniusTerm, NthOrderKinetics
from ansys_simulation_agent.cure.reaction_heat import ReactionHeatBasis, ReactionHeatModel
from .thermal import OfflineHeat


def cured_binding(raw, existing):
    law=Law("first_order",NthOrderKinetics(ArrheniusTerm(raw["cure_A_s_inv"],raw["cure_E_J_mol"])),
            (285.,370.),(0.,1.),"Declared synthetic kinetic parameters")
    heat=ReactionHeatModel(raw["reaction_enthalpy_J_kg_composite"],ReactionHeatBasis.PER_MASS_OF_COMPOSITE)
    heat.validate()
    initial=raw["existing_alpha"] if existing else raw["deposited_alpha"]
    require(0<=initial<=1,"Invalid independent pre-deposition material state")
    return Binding(law,initial,"Declared existing or deposited state",raw["density_kg_m3"],heat)


def gauges(mesh):
    lo=mesh.node_xyz_m.min(axis=0).tolist()
    hi=mesh.node_xyz_m.max(axis=0).tolist()
    return (
        {"point_m":lo,"dofs":["UX","UY","UZ"]},
        {"point_m":[hi[0],lo[1],lo[2]],"dofs":["UY","UZ"]},
        {"point_m":[lo[0],hi[1],lo[2]],"dofs":["UZ"]},
    )


def state_pin(parent, state, loads):
    h=sha256(f"{parent}:{state.step}:{state.time_s}:{asdict(state.ledger)}".encode("ascii"))
    for field in (state.temperature_K,state.active,state.born_step,state.alpha,state.alpha_at_birth,
                  state.alpha_rate_s_inv,loads):
        h.update(field.tobytes())
    return h.hexdigest().upper()


def replay(process, settings, cards, thermal, output, definition_sha256, *, scheme="implicit"):
    mesh=process.mesh
    mapping={}
    mechanical_cards={}
    for i,cell in enumerate(process.cells):
        mid=cell.track.material
        key=(mid,str(mesh.regions[i]))
        if key not in mapping:
            mapping[key]=cured_binding(cards[mid],cell.existing)
        if mid not in mechanical_cards:
            material=cards[mid]
            mechanical_cards[mid]=axial_card(f"material_{mid}",material["axial_compliance_Pa_inv"],
                     material["fiber_CTE_K_inv"],material["fiber_shrinkage"],material["gel_alpha"])
    policy=Policy(scheme)
    pin=identity({"process":definition_sha256,"mesh":mesh.fingerprint(),"settings":settings,
                  "cards":cards,"coupling":asdict(policy)})
    card=Card("Phase 6 synthetic multi-material sections","SYNTHETIC_BENCHMARK",
              "UNRELATED_TO_BPR","DECLARED_SYNTHETIC","Phase 6 benchmark",pin,mapping)
    projection=Projection(mesh,"gauss8")
    coupler=Coupler(projection,card,policy)
    backend=OfflineHeat(mesh,thermal,settings["ambient_K"],settings["film_W_m2K"])
    release=next((m.left_s for m in process.motions if m.kind=="release"),None)
    clamp=({"face":"all","dofs":["UX","UY","UZ"]},)
    schedule=Schedule(clamp,gauges(mesh) if release else (),release,
                      settings["release_max_K"] if release else None,
                      settings["release_max_delta_alpha"] if release else None)
    indexed=material_library(pin,*mechanical_cards.values())
    library=type(indexed)(indexed.cards,{(mid,"*"):c.name for mid,c in mechanical_cards.items()},pin)
    mechanics=Mechanics(mesh,library,schedule,pin)
    pure=np.full(len(mesh.node_ids),float(settings["ambient_K"]))
    state=coupler.initial(pure,pin)
    previous_commit=pin
    records,frames,events,thermal_delta,pure_history=[],[],[],[],[]
    zero=np.zeros(len(mesh.element_ids))
    for interval in process.intervals:
        pure_seed=backend.seed(pure,state.active,interval)
        no_cure=backend.prepare(interval,pure,pure_seed)(zero)
        pure=no_cure.temperature_K
        pure_history.append(pure)
        seed=backend.seed(state.temperature_K,state.active,interval)
        step=coupler.prepare(state,interval.right_s,seed,interval.active)
        solve=backend.prepare(interval,state.temperature_K,seed)
        def trial(current,load,_which):
            require(current is step,"Reused feedback trial lacks its committed parent")
            return solve(load)
        accepted=coupler.advance(step,trial)
        state=accepted.state
        commands=hgen_input(mesh,interval.active,accepted.mapped_hgen_W_m3)
        _,apdl_energy=load_energy_from_commands(commands,mesh,step.dt_s)
        hgen_difference=abs(apdl_energy-accepted.energy_increment.reaction_J)
        require(hgen_difference<=policy.heat_abs_J+policy.load_readback_relative*apdl_energy,
                "Serialized HGEN no longer conserves the accepted mapped reaction heat")
        require(not accepted.mapped_hgen_W_m3[~interval.active].any() and
                np.isnan(state.alpha[~interval.active]).all(),"Inactive material reached the coupled thermal step")
        for index in np.flatnonzero(interval.born):
            expected=mapping[int(mesh.material_ids[index]),str(mesh.regions[index])].initial_alpha
            require(np.all(state.alpha_at_birth[index]==expected),
                    "New material inherited chemical history through a shared temperature node")
        digest=state_pin(previous_commit,state,accepted.mapped_hgen_W_m3)
        frame=Increment(state.step,step.parent.time_s,state.time_s,seed,state.temperature_K,state.active,
                        state.born_step,accepted.alpha_left,state.alpha,state.alpha_at_birth,
                        state.alpha_rate_s_inv,pin,digest,asdict(state.ledger))
        local=[]
        structural=mechanics.advance(frame,event_sink=local.extend)
        events.extend(obj for obj in local if obj.role in {"BEFORE_RELEASE","AFTER_RELEASE"})
        thermal_delta.append(float(np.max(np.abs(state.temperature_K-pure))))
        point_T=projection.temperatures(state.temperature_K)
        records.append({"increment":state.step,"time_s":str(state.time_s),"joint_sha256":digest,
                        "parent_joint_sha256":previous_commit,
                        "active_elements":int(state.active.sum()),"structural_elements":int(structural.mechanical_active.sum()),
                        "mean_active_alpha":float(np.nanmean(state.alpha)),
                        "T_max_K":float(state.temperature_K[np.unique(mesh.connectivity[state.active])].max()),
                        "absolute_balance_error_J":abs(accepted.energy_increment.residual_J),
                        "source_J":accepted.energy_increment.laser_J,"birth_J":accepted.energy_increment.birth_J,
                        "mapped_reaction_J":accepted.energy_increment.reaction_J,
                        "chemical_reaction_J":accepted.energy_increment.chemical_J,
                        "serialized_HGEN_J":apdl_energy,"HGEN_roundtrip_abs_J":hgen_difference,
                        "convection_J":accepted.energy_increment.convection_J,
                        "storage_increment_J":accepted.energy_increment.storage_J,
                        "max_intracell_gauss_T_spread_K":float(np.ptp(point_T[state.active],axis=1).max()),
                        "max_intracell_gauss_alpha_spread":float(np.ptp(state.alpha[state.active],axis=1).max()),
                        "max_alpha_increment":float(np.nanmax(state.alpha-accepted.alpha_left)),
                        "peak_FE_force_residual_N":structural.free_residual_N,
                        "iterations":len(accepted.diagnostics)})
        previous_commit=digest
        frames.append((frame,accepted.mapped_hgen_W_m3))
    require(len(np.flatnonzero(state.active))==len(mesh.element_ids)
            and structural.mechanical_active.all(),"The example did not complete all births and gel events")
    if release:
        require([item.role for item in events]==["BEFORE_RELEASE","AFTER_RELEASE"]
                and all(item.time_s==release for item in events) and events[0].fixed!=events[1].fixed,
                "The release did not preserve the two same-clock structure states")
    events.append(structural)
    history=output/"ACCEPTED_OFFLINE_FIELDS.npz"
    atomic_npz(history, time_s=np.array([row["time_s"] for row in records]),
               joint_sha256=np.array([row["joint_sha256"] for row in records]),
               coordinates_m=mesh.node_xyz_m, connect_1_based=mesh.connectivity+1, material_id=mesh.material_ids,
               first_active_increment=mesh.first_active_step, material_axes=mesh.axes,
               temperature_K=np.stack([f.temperature_K for f,_ in frames]), pure_heat_offline_K=np.stack(pure_history),
               alpha=np.stack([f.alpha for f,_ in frames]), alpha_rate_s_inv=np.stack([f.alpha_rate_s_inv for f,_ in frames]),
               initial_alpha=np.stack([f.alpha_at_birth for f,_ in frames]), active=np.stack([f.active for f,_ in frames]),
               reaction_heat_W_m3=np.stack([rate for _,rate in frames]),
               mechanical_event=np.array([e.role for e in events]), mechanical_time_s=np.array([str(e.time_s) for e in events]),
               displacement_m=np.stack([e.displacement_m for e in events]), stress_Pa=np.stack([e.stress_Pa for e in events]),
               reaction_N=np.stack([e.reaction_N for e in events]), thermal_strain=np.stack([e.thermal_strain for e in events]),
               chemical_strain=np.stack([e.chemical_strain for e in events]), reference_strain=np.stack([e.reference_strain for e in events]))
    return {"thermal":"INDEPENDENT_OFFLINE_HEX8_BE","cure_feedback":f"EXISTING_PHASE4_{scheme.upper()}_GAUSS8",
            "coupling_policy":asdict(policy),
            "structure":"EXISTING_PHASE5_SEQUENTIAL_ELASTIC_HEX8","native_launches":0,
            "common_mesh_sha256":mesh.fingerprint(),"increments":len(records),"final_s":str(state.time_s),
            "release_s":str(release) if release else None,"activated_volume_m3":float(mesh.volume_m3.sum()),
            "initial_volume_m3":float(mesh.volume_m3[mesh.first_active_step==0].sum()),
            "total_laser_J":state.ledger.laser_J,"total_reaction_J":state.ledger.reaction_J,
            "balance_residual_J":state.ledger.residual_J,"max_feedback_vs_pure_thermal_K":max(thermal_delta),
            "max_T_K":max(row["T_max_K"] for row in records),"final_peak_U_m":float(np.linalg.norm(structural.displacement_m,axis=1).max()),
            "last":records[-1],"frames":records}
