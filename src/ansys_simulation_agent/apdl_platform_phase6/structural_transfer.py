"""Derive refined structural states from the accepted process increment sequence."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_platform_phase3.replay import atomic_npz
from ansys_simulation_agent.apdl_platform_phase5.mechanics import Mechanics, Schedule, legacy_mechanics
from ansys_simulation_agent.apdl_platform_phase5.native import mesh_for_apdl, render_model
from ansys_simulation_agent.apdl_platform_phase5.post import warpage
from ansys_simulation_agent.apdl_platform_phase5_followup.fixtures import axial_card, material_library
from ansys_simulation_agent.apdl_platform_smp.evidence import write_json

from .replay import gauges
from .solid_reference import Hex8Reference
from .subcells import split_hex8


def child_state(mapping, response, fixtures):
    """Each child has a uniform state sampled from one parent Gauss point."""
    child = mapping.mesh
    live = response.mechanical_active[mapping.parent_index]
    used = np.zeros(len(child.node_ids),dtype=bool)
    used[child.connectivity[live]] = True
    prescribed = legacy_mechanics().prescribed
    fixed = prescribed(mesh_for_apdl(child),used,fixtures) if live.any() else {}

    def sample(data):
        return np.repeat(mapping.sample_points(data)[:,None],8,axis=1)

    return SimpleNamespace(mechanical_active=live, fixed=fixed,
        compliance_local=sample(response.compliance_local), reference_strain=sample(response.reference_strain),
        thermal_strain=sample(response.thermal_strain), chemical_strain=sample(response.chemical_strain),
        temperature_at_points_K=sample(response.temperature_at_points_K),
        effective_alpha=sample(response.effective_alpha))


def referenced_components(mesh, result, mask):
    forces = result.reaction_N
    stress, strain = result.stress_Pa[mask], result.elastic_strain[mask]
    xyz = mesh.node_xyz_m
    top = ((xyz[:,2] == xyz[:,2].max()) & (xyz[:,1] == xyz[:,1].min()))
    present = np.unique(mesh.connectivity[mask])
    top &= np.isin(np.arange(len(xyz)),present)
    curvature = None
    if top.sum() >= 3:
        x = xyz[top,0]
        L = float(np.ptp(x))
        terms = np.polynomial.polynomial.polyfit((x-x.min())/L, result.displacement_m[top,2],2)
        curvature = float(-2*terms[2]/L**2)
    exposed = present[xyz[present,2] == xyz[present,2].max()]
    warp = warpage(xyz[exposed],result.displacement_m[exposed])
    return {"peak_displacement_m":float(np.linalg.norm(result.displacement_m[present],axis=1).max()),
            "peak_Sxx_Pa":float(np.abs(stress[:,:,0]).max()),
            "peak_elastic_xx":float(np.abs(strain[:,:,0]).max()),
            "maximum_support_reaction_N":float(np.abs(forces).max()),
            "force_resultant_N":float(np.abs(forces.sum(axis=0)).max()),
            "moment_resultant_Nm":float(np.abs(np.cross(xyz,forces).sum(axis=0)).max()),
            "top_line_curvature_per_m":curvature,"elastic_energy_J":result.energy_J,
            "detrended_top_warpage":None if warp is None else {k:v for k,v in warp.items() if k!="detrended_z_m"}}


def process_library(model, identity):
    keyed = {}
    for mat,v in model.cards.items():
        keyed[mat] = axial_card(f"material_{mat}",v["axial_compliance_Pa_inv"],
                              v["fiber_CTE_K_inv"],v["fiber_shrinkage"],v["gel_alpha"])
    library = material_library(identity,*keyed.values())
    return type(library)(library.cards,{(mid,"*"):card.name for mid,card in keyed.items()},identity)


def prepare_committed(archive, destination, subdivisions=(2,2,2), *, emit=False):
    """Prepare event evidence from a genuine native thermal archive, with no native launch.

    The bounded synthetic case uses zero reference displacement during the
    fully clamped phase. General unrestrained gel needs an actual native
    reference-recovery event before a model deck can be emitted.
    """
    source = list(archive.frames())
    model = archive.case
    require(len(source) == model.steps and source[-1].increment.right_s == 20,
            "The layered demo requires the entire 20 s native thermal trajectory")
    release_rows = [f for f in source if f.native_thermal_certificate["release_eligibility"] is not None]
    require(len(release_rows)==1, "The signed process has a single release eligibility event")
    decision = release_rows[0].native_thermal_certificate["release_eligibility"]
    release_time = release_rows[0].increment.right_s if decision["eligible"] else None
    clamped = ({"face":"all","dofs":["UX","UY","UZ"]},)
    identity = archive.identity
    mapping = split_hex8(model.definition,subdivisions)
    refined = mapping.mesh
    released = gauges(refined)
    parent = Mechanics(model.definition,process_library(model,identity),
        Schedule(clamped,gauges(model.definition) if release_time else (),release_time,
                 model.settings["release_max_K"] if release_time else None,
                 model.settings["release_max_delta_alpha"] if release_time else None),identity)
    solver = Hex8Reference(refined)
    output = Path(destination)
    output.mkdir(exist_ok=False,parents=True)
    stages, order, emitted = [], [], []
    native_rows = []
    birth = set()
    caches = {}
    for accepted in source:
        frame = accepted.increment
        snapshots = []
        actual = parent.advance(frame,event_sink=snapshots.extend)
        has_release = any(r.role=="AFTER_RELEASE" for r in snapshots)
        candidates = [*snapshots] if has_release and snapshots[-1].time_s==actual.time_s else [*snapshots,actual]
        initial_birth = np.flatnonzero(frame.active & ((frame.born_step==frame.step) | (frame.step==1)))
        born = [int(model.definition.element_ids[i]) for i in initial_birth if i not in birth]
        birth.update(map(int,initial_birth))
        if born:
            order.append({"event_id":f"{frame.step:06}_BIRTH","physical_step":frame.step,
                          "time_s":str(frame.left_s),"born_parent_elements":born,
                          "upstream_joint_sha256":frame.joint_sha256})
        for s in candidates:
            at_release = release_time is not None and (
                s.time_s > release_time or s.time_s == release_time and s.role not in {"PRE_EVENT","BEFORE_RELEASE"})
            mapped = child_state(mapping,s,released if at_release else clamped)
            event_id = f"{frame.step:06}_{s.role}_{len(order)+1:03}"
            item = {"event_id":event_id,"role":s.role,"time_s":str(s.time_s),"physical_step":frame.step,
                    "upstream_joint_sha256":frame.joint_sha256,"active_subcells":int(mapped.mechanical_active.sum())}
            order.append(item)
            if not mapped.mechanical_active.any():
                item["solver"] = "EMPTY_STRUCTURE"
                continue
            # This synthetic path clamps every displacement through formation.
            # Preserve the data dependency when a later process cannot use it.
            selected = mapped.mechanical_active
            require(np.max(np.abs(mapped.reference_strain[selected])) <= 1e-14,
                    "A nonzero gel configuration needs native reference recovery for the refined mesh")
            if s.role == "PRE_EVENT" and not at_release and len(mapped.fixed) == 3*len(np.unique(refined.connectivity[selected])):
                item["solver"] = "REFERENCE_ZERO_BY_EXACT_CLAMP"
                continue
            eigen = mapped.reference_strain+(mapped.thermal_strain+mapped.chemical_strain)
            bbar = solver.solve(selected,mapped.fixed,mapped.compliance_local,eigen,formulation="BBAR")
            full = solver.solve(selected,mapped.fixed,mapped.compliance_local,eigen,formulation="FULL")
            item["solver"] = "INDEPENDENT_SAME_MESH_BBAR_AND_FULL"
            item["BBAR"] = referenced_components(refined,bbar,selected)
            item["FULL"] = referenced_components(refined,full,selected)
            stages.append(item)
            number = len(stages)
            caches.update({f"u_{number}":bbar.displacement_m,f"stress_{number}":bbar.stress_Pa,
                           f"elastic_{number}":bbar.elastic_strain,f"reaction_{number}":bbar.reaction_N,
                           f"full_u_{number}":full.displacement_m,f"full_stress_{number}":full.stress_Pa,
                           f"full_elastic_{number}":full.elastic_strain,f"full_reaction_{number}":full.reaction_N,
                           f"thermal_strain_{number}":mapped.thermal_strain,f"chemical_strain_{number}":mapped.chemical_strain,
                           f"alpha_{number}":mapped.effective_alpha,f"temperature_K_{number}":mapped.temperature_at_points_K,
                           f"live_{number}":selected})
            if emit:
                name = f"hmdl{number:03}.inp"
                (output/name).write_text("\n".join(render_model(refined,mapped))+"\n",encoding="ascii",newline="\n")
                emitted.append(name)
                native_rows.append({"native_stage":number, "event_id":event_id, "role":s.role,
                                    "physical_step":frame.step, "physical_time_s":str(s.time_s),
                                    "joint_sha256":frame.joint_sha256, "active":selected.tolist(),
                                    "released":at_release,
                                    "fixed":{str(k):float(v) for k,v in mapped.fixed.items()}})
    require(len(stages) <= 137, "Native structure plan exceeds the provisional event bound")
    atomic_npz(output/"STRUCTURAL_REFERENCE.npz",**caches,coordinates_m=refined.node_xyz_m,
               connectivity=refined.connectivity,material_id=refined.material_ids,
               material_axes=refined.axes, parent_id=model.definition.element_ids[mapping.parent_index],
               parent_gauss_index=mapping.parent_gauss_index+1, subcell_volume_m3=refined.volume_m3,
               birth_step=refined.first_active_step, formation_time_s=parent.state.arrays["formation_time_s"],
               parent_formation_temperature_K=parent.state.arrays["reference_temperature_K"],
               parent_formation_alpha=parent.state.arrays["reference_alpha"])
    payload = {"source":identity,"status":"STRUCTURAL_OFFLINE_PLAN_AWAITING_SPATIAL_AND_NATIVE_RELEASE_CHECKS",
               "native_launches":0,"selected_subdivisions":subdivisions,"solid_elements":len(refined.element_ids),
               "nodes":len(refined.node_ids),"structural_solve_slots":len(stages),"thermal_steps":len(source),
               "release_policy":"HOLD_CLAMP_TO_FINAL_WHEN_THE_SIGNED_RELEASE_LIMITS_FAIL",
               "release_evidence":decision,"events":order,"unsigned_model_decks":emitted}
    write_json(output/"STRUCTURAL_EVENT_GRAPH.json",payload)
    if emit:
        write_json(output/"STRUCTURAL_NATIVE_ROWS.json",native_rows)
    return payload
