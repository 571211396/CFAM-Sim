"""Mode-specific offline preparation using the existing thermal and structural models."""

from copy import deepcopy
from fractions import Fraction
from pathlib import Path

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file
from ansys_simulation_agent.apdl_platform_phase3.replay import atomic_npz
from ansys_simulation_agent.apdl_platform_phase5.material import Card, Library
from ansys_simulation_agent.apdl_platform_phase5.mechanics import Mechanics, Schedule
from ansys_simulation_agent.apdl_platform_phase5.native import render_model
from ansys_simulation_agent.apdl_platform_phase6 import structural_transfer
from ansys_simulation_agent.apdl_platform_phase6.replay import gauges
from ansys_simulation_agent.apdl_platform_phase6.solid_reference import Hex8Reference
from ansys_simulation_agent.apdl_platform_phase6.subcells import split_hex8
from ansys_simulation_agent.apdl_platform_smp.surface import save_lines

from . import native, project


def thermal_stage(path, output):
    """Derive a distinct project revision for the native stage of a sequential run."""
    model=native.compile_project(path)
    mode=model.doc["mode"]
    require(mode in project.STRUCTURE_MODES,"Choose a sequential structural project")
    mechanics_library(model,thermal_only=mode=="THERMAL_STRESS")
    doc=native.snapshot(model)
    doc["sequence"]={"structural_mode":mode,"parent_project_sha256":project.identity(model.doc),"origin":str(Path(path).resolve())}
    doc["mode"]="COUPLED" if mode=="THERMAL_CURE_RESIDUAL" else (
        "DEPOSITION_THERMAL" if any(m.kind=="deposit" for m in model.process.motions) else "TRANSIENT_THERMAL")
    doc["project_id"]=model.doc["project_id"][:34]+"_heat"
    return project.save_project(output,doc)


def card_entry(raw,thermal_only):
    spec=deepcopy(raw["mechanical"])
    if "elastic_temperature_K" in spec:
        if thermal_only:
            require("gel_alpha" not in spec and spec["chemical"]["definition"]=="NONE" and len(spec["elastic_alpha"])==1,
                    f"{raw['name']}: thermal stress needs an alpha-independent card with no chemical shrinkage or gel threshold")
        return spec
    require(raw["classification"]=="SYNTHETIC_BENCHMARK",
            "Research materials require an explicit, provenance-typed V1.0/Phase 5 structural card")
    limits=raw["thermal"]["valid_T_K"]
    ref=raw["thermal"]["birth_K"]
    elastic=({"E_Pa":spec["E_Pa"],"nu":spec["nu"]} if spec["symmetry"]=="isotropic" else
             {"E_xyz_Pa":spec["E_Pa"],"nu12_23_13":spec["nu"],"G12_23_13_Pa":spec["G_Pa"]})
    chemical={"definition":"NONE"} if thermal_only else {"definition":"DIRECTIONAL_LINEAR_FRACTION","alpha":[0.,1.],
                                 "cumulative_positive_fraction":[[0.,0.,0.],spec["line_shrinkage_per_alpha"]]}
    entry={"symmetry":spec["symmetry"],"classification":raw["classification"],"source":raw["source"],
           "temperature_range_K":limits,"alpha_range":[0.,1.],"reference_K":ref,"reference_alpha":0.,
           "initial_reference":"ACCEPTED_INITIAL_STATE","elastic_temperature_K":[ref],"elastic_alpha":[0.],"elastic":[elastic],
           "thermal":{"definition":"INSTANTANEOUS","temperature_K":[ref],"directional_1_K":[spec["cte_per_K"]]},
           "chemical":chemical}
    if not thermal_only:
        entry["gel_alpha"]=spec["gel_alpha"]
    return entry


def mechanics_library(model,*,thermal_only):
    spectra={f"m{mid}":card_entry(raw,thermal_only) for mid,raw in model.cards.items()}
    library=Library({k:Card.parse(k,v) for k,v in spectra.items()},{(mid,"*"):f"m{mid}" for mid in model.cards},project.identity(spectra))
    return library


def steady_build(path, output):
    """A steady-only independent heat balance and unsigned APDL preparation."""
    case=native.compile_project(path)
    require(case.doc["mode"]=="STEADY_THERMAL" and len(case.process.motions)==1 and
            case.process.motions[0].kind in {"dwell","cool"},"Steady preparation needs a single stationary heater/film state")
    frame=case.process.intervals[0]
    require(frame.active.all() and not frame.born.any(),"Steady publication preparation requires a fixed active thermal mesh")
    n=case.mesh.node_count
    power=np.zeros(n)
    film=np.zeros(n)
    stiffness=np.zeros((n,n))
    for ij,k in zip(case.definition.connectivity,case.physics.ke,strict=True):
        stiffness[np.ix_(ij,ij)]+=k
    for face in frame.convection_faces:
        ij=np.asarray(face.node_ids)-1
        rate=frame.heat.get((face.element_id,face.face_number),0.)
        power[ij]+=rate*face.area_m2/4
        film[ij]+=case.physics.film*face.area_m2/4
    stiffness+=np.diag(film)
    rise=np.linalg.solve(stiffness,power)
    T=case.initial+rise
    residual=float(np.linalg.norm(stiffness@rise-power,np.inf))
    require(residual <= 1e-12+1e-9*np.linalg.norm(power,np.inf)
            and abs(float(film@rise)-power.sum()) <= 1e-12+1e-9*power.sum(),"Steady independent energy balance failed")
    folder=project.output_directory(output)
    folder.mkdir(parents=True,exist_ok=False)
    commands=[*case.solid_deck(),*case.surface_deck(frame),"FINISH","/SOLU","ANTYPE,STATIC","KBC,1","TOFFST,0",
              "EQSLV,SPARSE","OUTRES,ERASE","OUTRES,ALL,ALL","SOLVE","FINISH","SAVE","/EXIT,NOSAVE"]
    save_lines(folder/"STEADY_MODEL.inp",["FINISH","/CLEAR,NOSTART","/CONFIG,RESUPREC,0",*commands])
    atomic_npz(folder/"STEADY_REFERENCE.npz",node_ids=case.definition.node_ids,T_K=T,
               coordinates_m=case.definition.node_xyz_m,connectivity=case.definition.connectivity)
    state={"reference":"INDEPENDENT_STEADY_HEX8_FILM_BALANCE","native_launches":0,"unsigned_deck":str(folder/"STEADY_MODEL.inp"),
           "nodes":n,"solid_elements":len(case.conn),"applied_W":float(power.sum()),"film_loss_W":float(film@rise),
           "force_equation_abs_residual_W":residual,"max_temperature_K":float(T.max())}
    project.write_exclusive(folder/"STEADY_PLAN.json",state)
    return state


def prepare_structure(dataset, output, subdivisions=(2,2,2)):
    """Generate a sequential solver handoff from verified actual thermal commits."""
    from .results import NativeDataset
    require(isinstance(dataset,NativeDataset) and dataset.metadata["structure_input_ready"],"Use an accepted Workbench native thermal history")
    model=dataset.model
    sequence=model.doc.get("sequence")
    require(sequence and sequence["structural_mode"] in project.STRUCTURE_MODES,
            "The signed thermal stage is missing a declared structural project")
    thermal_only=sequence["structural_mode"]=="THERMAL_STRESS"
    library=mechanics_library(model,thermal_only=thermal_only)
    clamps=model.settings.get("fixture",{})
    fixture=clamps.get("type")
    require(fixture in {"clamp_all","clamp_base"},"Choose an explicit supported structural fixture")
    fixed=({"face":"all" if fixture=="clamp_all" else "zmin","dofs":["UX","UY","UZ"]},)
    eligibility=[r for r in dataset.series if r.get("release_eligibility") is not None]
    require(len(eligibility)<=1,"At most one release can be transferred")
    decision=eligibility[0] if eligibility else None
    release_time=Fraction(decision["physical_time_s"]) if decision and decision["release_eligibility"]["eligible"] else None
    schedule=Schedule(fixed,gauges(model.definition) if release_time else (),release_time,
                      model.settings["release_max_K"] if release_time else None,
                      model.settings["release_max_delta_alpha"] if release_time else None)
    mechanics=Mechanics(model.definition,library,schedule,dataset.identity)
    mapping=split_hex8(model.definition,tuple(subdivisions))
    refined=mapping.mesh
    solver=Hex8Reference(refined)
    target=project.output_directory(output)
    target.mkdir(parents=True,exist_ok=False)
    events=[]
    fields={}
    native_decks=[]
    for increment in dataset.increments():
        snapshots=[]
        final=mechanics.advance(increment,event_sink=snapshots.extend)
        if any(s.role=="AFTER_RELEASE" and s.time_s==final.time_s for s in snapshots):
            rows=snapshots
        else:
            rows=[*snapshots,final]
        for state in rows:
            event=len(events)+1
            name=f"{event:03d}_{state.role}_{state.step:03d}"
            released=release_time is not None and (state.time_s>release_time or state.time_s==release_time and
                                                    state.role not in {"PRE_EVENT","BEFORE_RELEASE"})
            record={"event":name,"time_exact_s":str(state.time_s),"role":state.role,
                    "upstream_joint_sha256":increment.joint_sha256,"released":released,
                    "parents_born_at_this_physical_step":model.definition.element_ids[increment.born_step==increment.step].tolist()}
            events.append(record)
            if not state.mechanical_active.any():
                record["status"]="EMPTY_BEFORE_STRESS_FORMATION"
                continue
            child=structural_transfer.child_state(mapping,state,gauges(refined) if released else fixed)
            live=child.mechanical_active
            eigen=child.reference_strain+(child.thermal_strain+child.chemical_strain)
            reference=solver.solve(live,child.fixed,child.compliance_local,eigen,formulation="BBAR")
            record["status"]="INDEPENDENT_BBAR_REFERENCE"
            record["metrics"]=structural_transfer.referenced_components(refined,reference,live)
            fields.update({f"u_{event}":reference.displacement_m,f"stress_{event}":reference.stress_Pa,
                           f"elastic_{event}":reference.elastic_strain,f"reaction_{event}":reference.reaction_N,
                           f"thermal_{event}":child.thermal_strain,f"chemical_{event}":child.chemical_strain,
                           f"reference_{event}":child.reference_strain,f"live_{event}":live})
            if np.max(np.abs(child.reference_strain[live])) <= 1e-14:
                deck=target/f"hmdl{event:03d}.inp"
                save_lines(deck,render_model(refined,child))
                native_decks.append({"event":name,"file":deck.name,"sha256":sha_file(deck)})
            else:
                record["native_preparation_boundary"]="NONZERO_REFINED_GEL_REFERENCE_REQUIRES_NATIVE_REFERENCE_RECOVERY"
    atomic_npz(target/"STRUCTURAL_REFERENCE.npz",**fields,coordinates_m=refined.node_xyz_m,
               connectivity=refined.connectivity,material_id=refined.material_ids,material_axes=refined.axes,
               parent_ids=model.definition.element_ids[mapping.parent_index],
               formation_time_s=mechanics.state.arrays["formation_time_s"])
    shape={"mode":sequence["structural_mode"],"source":dataset.identity,"nodes":len(refined.node_ids),"solids":len(refined.element_ids),
           "independent_reference":"BBAR_HEX8","native_launches":0,"release_guard":decision and decision["release_eligibility"],
           "subdivisions":list(subdivisions),"events":events,"unsigned_native_model_decks":native_decks,
           "structural_publication":"Requires native model, spatial error and signed independent approval review"}
    project.write_exclusive(target/"STRUCTURAL_EVENT_GRAPH.json",shape)
    return {k:v for k,v in shape.items() if k not in {"events","unsigned_native_model_decks"}} | {"event_count":len(events),
                                                                                             "deck_count":len(native_decks)}
