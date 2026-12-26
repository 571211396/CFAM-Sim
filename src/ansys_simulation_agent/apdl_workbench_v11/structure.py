"""Release project-derived structural events to the verified Phase 6 executor."""

import argparse
from copy import deepcopy
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from ansys_simulation_agent.apdl_platform.paths import PROJECT, project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase3.replay import atomic_npz
from ansys_simulation_agent.apdl_platform_phase5.mechanics import Mechanics, Schedule
from ansys_simulation_agent.apdl_platform_phase5.native import TOLERANCE, audit_commands, decode_inputs, driver, render_model
from ansys_simulation_agent.apdl_platform_phase5_followup import coordinate_release, native_suite
from ansys_simulation_agent.apdl_platform_phase6 import native_structure, native_structure_outputs, structural_transfer
from ansys_simulation_agent.apdl_platform_phase6.native_structure_r2 import COMPARISON
from ansys_simulation_agent.apdl_platform_phase6.replay import gauges
from ansys_simulation_agent.apdl_platform_phase6.solid_reference import Hex8Reference
from ansys_simulation_agent.apdl_platform_phase6.subcells import split_hex8
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.surface import save_lines
from ansys_simulation_agent.apdl_workbench import native, project, results, stages


from ansys_simulation_agent.portable import ROOT
TEMPLATE=ROOT/"engine/structural"
TEMPLATE_SHA="RETIRED_NOT_A_PUBLIC_INPUT"
SOURCE_POLICY="WORKBENCH_V11_SAFE_NATIVE_JOINT_POST_AND_SPATIAL_REVIEW_V1"
STATUS="OFFLINE_PREPARED_WORKBENCH_V11_STRUCTURE_PENDING"
ENTRY=native_structure.ENTRY.replace("apdl_platform_phase6.native_structure", "apdl_workbench_v11.structure")
GRAPH="STRUCTURAL_EVENT_GRAPH.json"
PLAN="STRUCTURAL_PROBE_PLAN.json"
MASTER="structural_batch.inp"


def open_thermal(candidate,evidence,index_sha256):
    d=results.NativeDataset(candidate,evidence,index_sha256)
    require(d.model.doc["mode"] in {"COUPLED","THERMAL_CURE","TRANSIENT_THERMAL","DEPOSITION_THERMAL"} and
            d.metadata["structure_input_ready"],"Structure requires complete, safe, actual signed thermal POSTs")
    return d


def _case_policy(dataset):
    source=dataset.model
    seq=source.doc.get("sequence",{})
    mode=seq.get("structural_mode", "THERMAL_CURE_RESIDUAL" if source.doc["mode"] in project.CURE_MODES else "THERMAL_STRESS")
    library=stages.mechanics_library(source,thermal_only=mode=="THERMAL_STRESS")
    fixture=source.settings["fixture"]
    mapping={"clamp_all":"all","clamp_base":"zmin"}
    require(fixture["type"] in mapping,"Structural project is missing a supported fixture")
    fixed=({"face":mapping[fixture["type"]],"dofs":["UX","UY","UZ"]},)
    decisions=[row for row in dataset.series if row.get("release_eligibility") is not None]
    require(len(decisions)<=1,"At most one explicitly eligible fixture release can be transferred")
    decision=decisions[0] if decisions else None
    release=Fraction(decision["physical_time_s"]) if decision and decision["release_eligibility"]["eligible"] else None
    schedule=Schedule(fixed,gauges(source.definition) if release else (),release,
                     source.settings["release_max_K"] if release else None,
                     source.settings["release_max_delta_alpha"] if release else None)
    return mode, library,fixed,schedule,decision


def assessment(dataset):
    mode,library,fixed,schedule,decision=_case_policy(dataset)
    source=dataset.model
    frame=dataset.frame(dataset.count-1)
    alpha=frame.fields.get("alpha")
    final_delta=None
    if alpha is not None:
        name=dataset.work/f"joint{dataset.count:03d}.npz"
        from io import BytesIO
        with np.load(BytesIO(dataset.read(name)),allow_pickle=False) as f:
            a,b=f["alpha"],f["alpha_left"]
        final_delta=float(np.max((a-b)[np.isfinite(a)&np.isfinite(b)],initial=0.))
    return {"mode":mode,"source_index_sha256":dataset.identity,"native_thermal_steps":dataset.count,
            "material_library_sha256":library.identity,"fixture":fixed,"original_release_decision":decision,
            "usable_release_exact_s":str(schedule.release_s) if schedule.release_s is not None else None,
            "observed_final_max_K":results.extrema(frame,"temperature")["max"]["value"],"observed_final_max_delta_alpha":final_delta,
            "release_temperature_guard_K":source.settings["release_max_K"],
            "release_delta_alpha_guard":source.settings["release_max_delta_alpha"],
            "workflow":"RELEASED_SEQUENCE" if schedule.release_s is not None else "CLAMPED_SEQUENCE"}


def variant(dataset, output, extra_time):
    from .research import transform
    require(assessment(dataset)["usable_release_exact_s"] is None,"The signed native history already includes a usable release")
    doc=deepcopy(dataset.model.doc)
    key=doc["project_id"][:29]+"_cooled"
    body=transform(doc,{"name":key,"additional_cooling_s":str(Fraction(extra_time)),"release":True})
    body["sequence"]={"structural_mode":"THERMAL_CURE_RESIDUAL","parent_project_sha256":project.identity(doc),
                      "parent_native_index_sha256":dataset.identity,"variant":"EXTENDED_COOLING_AND_RELEASE_CHECK"}
    p=project.save_project(output,body)
    model=native.compile_project(p)
    selected,_,comparison=native.independent_reference(model,project.identity(body),native.reference_code())
    release_row=next(row for row in model.rows() if row["release_at_right"])
    i=release_row["step"]-1
    temperature=selected["temperature_K"][i]
    nodes=np.unique(model.definition.connectivity[model.interval(i+1).active])
    a,b=selected["alpha"][i],selected["alpha"][i-1]
    finite=np.isfinite(a)&np.isfinite(b)
    T=float(temperature[nodes].max())
    delta=float(np.max((a-b)[finite],initial=0.))
    result={"project":str(p),"project_sha256":sha_file(p),"physical_steps":model.steps,
            "candidate_release_exact_s":release_row["right_s"],"offline_temperature_max_K":T,"offline_alpha_increment_max":delta,
            "offline_guard_met":T<=model.settings["release_max_K"] and delta<=model.settings["release_max_delta_alpha"],
            "native_release_verified":False,"independent_reference":comparison}
    project.write_exclusive(p.with_name(p.stem+"_assessment.json"),result)
    return result


def _states(dataset):
    _,library,fixed,schedule,_=_case_policy(dataset)
    model=dataset.model
    runner=Mechanics(model.definition,library,schedule,dataset.identity)
    entries=[]
    for inc in dataset.increments():
        snapshots=[]
        last=runner.advance(inc,event_sink=snapshots.extend)
        frames=snapshots if any(s.role=="AFTER_RELEASE" and s.time_s==last.time_s for s in snapshots) else [*snapshots,last]
        for state in frames:
            ordinal=len(entries)+1
            released=schedule.release_s is not None and (state.time_s>schedule.release_s or state.time_s==schedule.release_s
                     and state.role not in {"PRE_EVENT","BEFORE_RELEASE"})
            event={"event_id":f"{ordinal:03}_{state.role}_{state.step:03}","role":state.role,
                   "physical_step":state.step,"physical_time_s":str(state.time_s),"joint_sha256":inc.joint_sha256,
                   "released":released,"available_for_native":False}
            if not state.mechanical_active.any():
                event["qualification"]="EMPTY_PRE_GEL_DOMAIN"
            else:
                value=float(np.max(np.abs(state.reference_strain[state.mechanical_active])))
                event["max_abs_reference_strain"]=value
                event["available_for_native"]=value<=1e-14
                event["qualification"]="VERIFIED_ZERO_REFERENCE_FORMULATION" if value<=1e-14 else "NONZERO_REFINED_REFERENCE_REQUIRES_VALIDATION"
            entries.append((event,state))
    return fixed,entries


def _measure(solver, child):
    mask=child.mechanical_active
    eigen=child.reference_strain+(child.thermal_strain+child.chemical_strain)
    return solver.solve(mask,child.fixed,child.compliance_local,eigen,formulation="BBAR"),eigen


def _spatial(coarse,fine):
    gap={}
    limits=native_structure.SPATIAL_LIMITS
    for name,maximum,absolute in (("peak_displacement_m",limits["displacement_relative"],TOLERANCE["displacement_m"]),
           ("top_line_curvature_per_m",limits["curvature_relative"],1e-7),
           ("peak_Sxx_Pa",limits["Sxx_relative"],TOLERANCE["stress_Pa"]),
           ("peak_elastic_xx",limits["elastic_xx_relative"],TOLERANCE["elastic_strain"])):
        a,b=coarse[name],fine[name]
        if a is not None and b is not None:
            difference=abs(a-b)
            allowance=max(absolute,abs(b)*maximum)
            gap[name]={"absolute_difference":difference,"allowance":allowance,"pass":difference<=allowance}
    for name,cap in (("force_resultant_N",limits["force_abs_N"]),("moment_resultant_Nm",limits["moment_abs_Nm"])):
        value=max(coarse[name],fine[name])
        gap[name]={"value":value,"allowance":cap,"pass":value<=cap}
    return gap


def prepare(candidate,evidence,index_sha256,output,*,steps=None,z_children=2):
    require(z_children in {2,4,8},"Choose a structural thickness comparison from the checked 2/4/8 refinement family")
    dataset=open_thermal(candidate,evidence,index_sha256)
    fixed,entries=_states(dataset)
    chosen=sorted(set(steps)) if steps is not None else None
    applicable=[(e,s) for e,s in entries if e["available_for_native"] and
                (chosen is None or e["physical_step"] in chosen)]
    if chosen is None:
        endpoints=[p for p in applicable if p[0]["role"] in {"PHYSICAL_ENDPOINT","BEFORE_RELEASE","AFTER_RELEASE"}]
        if len(endpoints)>3:
            applicable=[endpoints[0],endpoints[len(endpoints)//2],endpoints[-1]]
        else:
            applicable=endpoints
    require(len(applicable)<=137,"The signed driver is limited to 137 selected structural events")
    target=project.output_directory(output)
    target.mkdir(parents=True,exist_ok=False)
    model=dataset.model.definition
    mapping,tofine=split_hex8(model,(2,2,z_children)),split_hex8(model,(2,2,2*z_children))
    mesh=mapping.mesh
    solver,fine_solver=Hex8Reference(mesh),Hex8Reference(tofine.mesh)
    rows=[]
    arrays={k:getattr(mesh,k) for k in ("node_ids","node_xyz_m","element_ids","connectivity","material_ids","regions",
                                       "axes","volume_m3","first_active_step")}
    for event,state in applicable:
        child=structural_transfer.child_state(mapping,state,gauges(mesh) if event["released"] else fixed)
        fine_child=structural_transfer.child_state(tofine,state,gauges(tofine.mesh) if event["released"] else fixed)
        bbar,eigen=_measure(solver,child)
        fine,_=_measure(fine_solver,fine_child)
        live=child.mechanical_active
        gaps=_spatial(structural_transfer.referenced_components(mesh,bbar,live),
                      structural_transfer.referenced_components(tofine.mesh,fine,fine_child.mechanical_active))
        event["spatial_review"]=gaps
        if not all(v["pass"] for v in gaps.values()):
            event["qualification"]="REVIEWED_SPATIAL_LIMIT_EXCEEDED"
            continue
        full=solver.solve(live,child.fixed,child.compliance_local,eigen,formulation="FULL")
        n=len(rows)+1
        row={k:event[k] for k in ("event_id","role","physical_step","physical_time_s","joint_sha256","released")}
        row.update(native_stage=n,active=live.tolist(),fixed={str(k):float(v) for k,v in child.fixed.items()},comparison=COMPARISON)
        rows.append(row)
        for prefix,reference in (("",bbar),("full_",full)):
            stress,elastic=reference.stress_Pa,reference.elastic_strain
            arrays.update({f"{prefix}u_{n}":reference.displacement_m,f"{prefix}stress_{n}":stress.mean(axis=1),
                           f"{prefix}elastic_{n}":elastic.mean(axis=1),f"{prefix}reaction_{n}":reference.reaction_N})
            if not prefix:
                arrays.update({f"stress_gauss_{n}":stress,f"elastic_gauss_{n}":elastic,
                               f"thermal_strain_{n}":child.thermal_strain,f"chemical_strain_{n}":child.chemical_strain})
        save_lines(target/f"hmdl{n:03}.inp",render_model(mesh,child))
    graph=assessment(dataset)|{"thermal_candidate":str(Path(candidate).resolve()),"thermal_evidence":str(dataset.evidence),
         "thermal_release_sha256":dataset.release_sha,"nodes":len(mesh.node_ids),"elements":len(mesh.element_ids),
         "selected_native_events":len(rows),"source_event_count":len(entries),"events":[e for e,_ in entries],"launches":0}
    project.write_exclusive(target/GRAPH,graph)
    if rows:
        response=[SimpleNamespace(mechanical_active=np.asarray(r["active"]),fixed={int(k):v for k,v in r["fixed"].items()},
                                  role=r["role"]) for r in rows]
        master=driver(mesh,response)+["/EXIT,NOSAVE"]
        decks=[(target/f"hmdl{i:03}.inp").read_text("ascii").splitlines() for i in range(1,len(rows)+1)]
        audit_commands(master,decks)
        save_lines(target/MASTER,master)
        atomic_npz(target/"REFERENCE.npz",**arrays)
        project.write_exclusive(target/PLAN,{"stages":rows,"study":{k:v for k,v in graph.items() if k!="events"}|
                {"subdivisions":[2,2,z_children],"spatial_reference_subdivisions":[2,2,2*z_children],"spatial_limits":native_structure.SPATIAL_LIMITS}})
    return {k:v for k,v in graph.items() if k!="events"}|{"output":str(target)}


def _request(root,release):
    return native_suite.request(root,release)|{"coordinate_policy":coordinate_release.POLICY}


def publish(prepared):
    prepared=project.output_directory(prepared)
    graph=project.load_json(prepared/GRAPH)
    require(graph["selected_native_events"]>0,"No independently qualified structural events are available for native publication")
    source=open_thermal(graph["thermal_candidate"],graph["thermal_evidence"],graph["source_index_sha256"])
    verified_sha(TEMPLATE/"OFFLINE_RELEASE.json",TEMPLATE_SHA)
    kernel=project.load_json(TEMPLATE/"OFFLINE_RELEASE.json")
    kit={}
    names=("atomic_ack.py",native_structure.ENGINE,coordinate_release.WORKER)
    for filename in names:
        path=TEMPLATE/filename
        verified_sha(path,kernel["files"][str(path)])
        kit[filename]=path.read_bytes()
    plan=project.load_json(prepared/PLAN)
    count=len(plan["stages"])
    require(count==graph["selected_native_events"],"Prepared stage count differs")
    derived_names=(MASTER,*[f"hmdl{i:03}.inp" for i in range(1,count+1)])
    sealed_input={name:sha_file(prepared/name) for name in (*derived_names,GRAPH,PLAN,"REFERENCE.npz")}
    policy_source=Path(__file__).resolve()
    stamp=project.identity({"prepared":sealed_input,"source":source.identity,"policy":sha_file(policy_source)})[:12].lower()
    case="wb11_structure_"+stamp
    root=smp.CANDIDATES/case
    require(not root.exists(),"Use an existing identical release or generate a distinct structural plan")
    # Validate earlier than publication. The candidate directory is fresh and immutable afterwards.
    commands=[(prepared/n).read_text("ascii").splitlines() for n in derived_names]
    audit_commands(commands[0],commands[1:])
    root.mkdir(exist_ok=False)
    decks=root/"structural"
    decks.mkdir()
    (root/"config").mkdir()
    (root/"config/ack_case.toml").write_bytes(f"[numerical]\nmax_steps = {count}\n".encode("ascii"))
    for name in derived_names:
        (decks/name).write_bytes((prepared/name).read_bytes())
    for name in (GRAPH,PLAN,"REFERENCE.npz"):
        (root/name).write_bytes((prepared/name).read_bytes())
    for name,content in kit.items():
        (root/name).write_bytes(content)
    (root/"batch_entry.py").write_bytes(ENTRY.encode("ascii"))

    pins={p:pin for p,pin in kernel["files"].items() if Path(p).suffix.lower() in {".py",".exe",".dll",".pyd"}
          and not Path(p).is_relative_to(TEMPLATE)}
    pins.update({str(TEMPLATE/n):kernel["files"][str(TEMPLATE/n)] for n in names})
    pins[str(TEMPLATE/"OFFLINE_RELEASE.json")]=TEMPLATE_SHA
    pins[str(policy_source)]=sha_file(policy_source)
    for n in ("OFFLINE_RELEASE.json","batch_entry.py"):
        path=Path(graph["thermal_candidate"])/n
        pins[str(path)]=sha_file(path)
    pins[str(source.evidence/"NATIVE_EVIDENCE_SHA256_INDEX.json")]=source.identity
    for n in ("BATCH_NATIVE_RECEIPT.json","JOINT_CONTRACT.json","LIFECYCLE.jsonl","JOB_EXIT.json"):
        path=source.evidence/n
        pins[str(path)]=source.pins[str(path)]
    for row in plan["stages"]:
        step=row["physical_step"]
        path=source.work/f"joint_commit{step:03}.json"
        require(source.pins[str(path)]==row["joint_sha256"],"Structural event is unbound to its actual thermal commit")
        for n in (f"joint_commit{step:03}.json",f"joint{step:03}.npz",f"field{step:03}.npz"):
            file=source.work/n
            pins[str(file)]=source.pins[str(file)]
    pins.update({str(p):sha_file(p) for p in root.rglob("*") if p.is_file()})
    release={"case":"workbench_v11_process","case_id":case,"version":case.upper()+"_R1","scope":case.upper()+"_SINGLE_RUN","status":STATUS,
          "source_native_index_sha256":source.identity,"source_native_evidence":str(source.evidence),
          "expected_solves":count,"MAPDL_launches":0,"SOLVE_calls":0,"engineering_policy":smp.POLICY,
          "source_acceptance_policy":SOURCE_POLICY,"coordinate_policy":coordinate_release.POLICY,"resources":native_structure.CAPS,
          "closeout_policy":native_suite.policy(),"science_thresholds":TOLERANCE,"backend":kernel["backend"],
          "master":MASTER,"python":str(Path(sys.executable).resolve()),"files":pins}
    project.write_exclusive(root/"OFFLINE_RELEASE.json",release)
    project.write_exclusive(root/"SINGLE_RUN_REQUEST.json",_request(root,release))
    verify(root)
    return root


def verify(path):
    root=project_path(path)
    release=project.load_json(root/"OFFLINE_RELEASE.json")
    require(root.parent==smp.CANDIDATES and root.name==release["case_id"] and root.name.startswith("wb11_structure_")
            and release["status"]==STATUS and release["source_acceptance_policy"]==SOURCE_POLICY
            and release["engineering_policy"]==smp.POLICY and release["coordinate_policy"]==coordinate_release.POLICY
            and release["closeout_policy"]==native_suite.policy() and release["science_thresholds"]==TOLERANCE and
            release["resources"]==native_structure.CAPS and release["MAPDL_launches"]==release["SOLVE_calls"]==0,
            "Structural release does not match the workbench policies")
    expect={Path(p) for p in release["files"] if Path(p).is_relative_to(root)}
    require(expect|{root/"OFFLINE_RELEASE.json",root/"SINGLE_RUN_REQUEST.json"}=={p for p in root.rglob("*") if p.is_file()},
            "Structural package inventory differs")
    for file,pin in release["files"].items():
        verified_sha(file,pin)
    mesh,rows,ref=decode_inputs(root)
    n=release["expected_solves"]
    require(1<=n==len(rows)<=137 and all(r["native_stage"]==k and r["comparison"]==COMPARISON and
            len(r["active"])==len(mesh.element_ids) and any(r["active"]) for k,r in enumerate(rows,1)),"Invalid signed event layout")
    phy=project.load_json(root/GRAPH)
    require(phy["source_index_sha256"]==release["source_native_index_sha256"] and
            (phy["usable_release_exact_s"] or not any(r["released"] for r in rows)),"An unsigned release event is not allowed")
    decks=root/"structural"
    audit_commands((decks/MASTER).read_text("ascii").splitlines(),
                   [(decks/f"hmdl{i:03}.inp").read_text("ascii").splitlines() for i in range(1,n+1)])
    require(project.load_json(root/"SINGLE_RUN_REQUEST.json")==_request(root,release),"The approval payload differs from the installed candidate")
    return release


def argv(candidate,grant,digest,evidence):
    root=project_path(candidate)
    verify(root)
    return [sys.executable,"-I","-B","-X","utf8",str(root/"batch_entry.py"),"--native-structure",
            "--approval-file",str(project_path(grant)),"--approval-sha256",digest,"--evidence-root",str(project_path(evidence))]


def entry(root,options=None):
    cli=argparse.ArgumentParser(description=__doc__)
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan",action="store_true")
    mode.add_argument("--native-structure",action="store_true")
    cli.add_argument("--approval-file")
    cli.add_argument("--approval-sha256")
    cli.add_argument("--evidence-root")
    args=cli.parse_args(options)
    root=project_path(root)
    smp.configure(root)
    release=verify(root)
    if args.plan:
        report=_request(root,release)
    else:
        grant=smp.approved_grant(root,release,args.approval_file,args.approval_sha256)
        require(grant.get("production_closeout_policy")==native_suite.policy()["name"] and
                grant.get("source_acceptance_policy")==SOURCE_POLICY and grant.get("coordinate_policy_approval")==coordinate_release.POLICY
                and args.evidence_root,"Exact structural source, coordinate and production policy grant required")
        spec=importlib.util.spec_from_file_location("signed_workbench_structure",root/native_structure.ENGINE)
        engine=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(engine)
        with smp.launch_lock():
            report=engine.run(root,release,grant,smp.Evidence(project_path(args.evidence_root)))
    print(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    return 0 if args.plan or report["status"]=="NATIVE_STRUCTURE_AND_CLOSEOUT_VERIFIED" else 2


class Dataset(results.Phase6Dataset):
    """Load formal structural releases into the original structural viewer."""

    def __init__(self,candidate,evidence,index_sha256):
        root=project_path(candidate)
        location=project_path(evidence)
        require(location.parent==smp.RUNS,"Structural result registry required")
        smp.configure(root)
        release=verify(root)
        index=location/"NATIVE_EVIDENCE_SHA256_INDEX.json"
        self.pin=verified_sha(index,index_sha256)
        indexed=project.load_json(index)
        pins=indexed["files"]
        receipt=location/"BATCH_NATIVE_RECEIPT.json"
        verified_sha(receipt,pins[str(receipt)])
        raw=project.load_json(receipt)
        self.count=release["expected_solves"]
        expected=list(range(1,self.count+1))
        require(raw["MAPDL_launches"]==1 and raw["actual_POST_ACK"]==raw["stages_POST_committed"]==expected
                and raw["SOLVE_calls"]==self.count and raw["science"]=="NATIVE_STRUCTURE_AND_INDEPENDENT_RST_VERIFIED"
                and raw["data_integrity"] and indexed["status"]==raw["status"],"Structural results are not formally committed")
        claim=Path(raw["claim"]["path"])
        require(claim.parent==smp.CLAIMS,"Invalid structural authorization registry")
        verified_sha(claim,raw["claim"]["sha256"])
        bound=project.load_json(claim)
        work=Path(raw["work"]).resolve(strict=True)
        require(bound==raw["claim"]["binding"] and bound["release_sha256"]==sha_file(root/"OFFLINE_RELEASE.json")
                and bound["evidence_root"]==str(location) and bound["work"]==str(work),"Selected release and formal structural run differ")
        mesh,rows,ref=decode_inputs(root)
        self.xyz,self.cells=mesh.node_xyz_m,mesh.connectivity
        self.key=release["case_id"]
        self.structural=True
        arrays=[]
        self.series=[]
        self.stage_sha=[]
        for n,row in enumerate(rows,1):
            stage=work/f"structural_stage{n:03}.json"
            verified_sha(stage,pins[str(stage)])
            doc=project.load_json(stage)
            require(all(doc[k]==v for k,v in row.items()),"A structural POST differs from its event")
            for ext in ("rst","db"):
                path=work/f"hist{n:03}.{ext}"
                require(pins[str(path)]==doc["native"][ext]["sha256"],"POST file identity differs")
                verified_sha(path,pins[str(path)])
            require(doc["DPF"]["header"]["PrecKey"]==0 and "same_mesh_BBAR_gauss_max_abs" in doc["DPF"]["readback"],
                    "Structural result lacks binary64 and independent RST evidence")
            field=work/f"hs{n:03}.txt"
            verified_sha(field,doc["export"]["sha256"])
            require(pins[str(field)]==doc["export"]["sha256"],"Structural field export differs from the index")
            data,errors=native_structure.compare_stage(field.read_bytes(),mesh,row,ref,n)
            require(doc["errors"]==errors,"Structural field comparison differs from formal evidence")
            item,fibre,warp=native_structure_outputs.stage_metrics(mesh,data,row,doc,ref)
            thermal=ref[f"thermal_strain_{n}"][:,0].copy()
            chemical=ref[f"chemical_strain_{n}"][:,0].copy()
            active=np.asarray(row["active"],bool)
            thermal[~active]=chemical[~active]=np.nan
            self.series.append(item)
            self.stage_sha.append(pins[str(stage)])
            arrays.append({"mechanically_active":active,"displacement_m":data.u,"stress_global_Pa":data.stress,
                "elastic_strain_global":data.elastic,"reaction_N":data.reactions,"top_detrended_z_m":warp,
                "thermal_strain_global":thermal,"chemical_strain_global":chemical,"total_strain_since_gel_global":data.elastic+(thermal+chemical)})
        self.data={name:np.stack([a[name] for a in arrays]) for name in arrays[0]}
        self.data.update(exact_time_s=np.asarray([r["physical_time_s"] for r in rows]),event_id=np.asarray([r["event_id"] for r in rows]),
                         thermal_joint_sha256=np.asarray([r["joint_sha256"] for r in rows]),node_id=mesh.node_ids,
                         element_id=mesh.element_ids,material_id=mesh.material_ids,material_axes=mesh.axes)
        self.metadata={"case":self.key,"frames":self.count,"science":raw["science"],"engineering":raw["status"],
                       "evidence_index_sha256":self.pin,"source":"ANSYS_DPF_ELEMENT_MEANS_AND_DERIVED_LOCAL_STRESS"}

    def frame(self,index):
        frame=super().frame(index)
        frame.source_sha256=self.stage_sha[index]
        return frame
