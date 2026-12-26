"""Read committed variable-clock checkpoints and replay them independently."""

from dataclasses import asdict
from fractions import Fraction
import json
from pathlib import Path
from io import BytesIO
import math

import numpy as np

from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_bpr_r2.reader import parse_payload
from ansys_simulation_agent.apdl_platform_phase2.state import ack_events
from ansys_simulation_agent.apdl_platform_phase3.history import require, verified_sha
from ansys_simulation_agent.apdl_platform_phase4 import checkpoint
from ansys_simulation_agent.apdl_platform_phase4.engine import JointState, Ledger
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.surface_run import vector
from ansys_simulation_agent.apdl_workbench import native, project, results


def decode(raw, expected_sha256, contract, coupler, committed_step):
    from hashlib import sha256
    require(sha256(raw).hexdigest().upper()==expected_sha256,"Joint state SHA-256 mismatch")
    stamp=checkpoint.identity(contract)
    edges=tuple(map(Fraction,contract["clock_edges_s"]))
    require(edges[0]==0 and all(r>l for l,r in zip(edges,edges[1:])) and type(committed_step) is int
            and 0<committed_step<len(edges),"Invalid signed variable clock")
    with np.load(BytesIO(raw),allow_pickle=False) as data:
        meta=json.loads(str(data["metadata"]))
        arrays={key:data[key] for key in checkpoint.ARRAYS}
    require(meta["schema"]==checkpoint.SCHEMA and meta["contract"]==contract and meta["contract_sha256"]==stamp
            and meta["convergence"] and meta["thermal_source"] and type(meta["step"]) is int
            and meta["step"]==committed_step and Fraction(meta["physical_time_s"])==edges[committed_step],
            "Joint checkpoint clock, contract or physical acceptance evidence differs")
    state=JointState(committed_step,edges[committed_step],**arrays,ledger=Ledger(**meta["ledger"]),parent_identity=stamp)
    checkpoint.validate_state(state,coupler)
    return state


def restore(dataset, step):
    smp.configure(getattr(dataset,"candidate",None))
    require(type(step) is int and 1<=step<=dataset.count,"Select a formally published joint step")
    model=dataset.model
    body=dataset.chain[step-1]
    tag=f"{step:03d}"
    names={f"check{tag}.db",f"check{tag}.rth"}
    require(body["status"]=="POST_ACK_COMMITTED" and set(body["native_checkpoint"])==names
            and step in model.checkpoints,"Only a joint POST with independent DB/RTH proof can be restored")
    contract=json.loads(dataset.read(dataset.evidence/"JOINT_CONTRACT.json"))
    require(checkpoint.identity(contract)==body["contract_sha256"] and
            tuple(map(Fraction,contract["clock_edges_s"]))==(Fraction(0),*(s.right_s for s in model.process.intervals)),
            "Joint clock or source contract changed")
    release=project.load_json(dataset.candidate/"OFFLINE_RELEASE.json") if hasattr(dataset,"candidate") else None
    if release is not None:
        require(contract["thermal_input_sha256"]==release["model"]["payload_sha256"],"Thermal process identity differs")
    coupler=model.coupler(contract["thermal_input_sha256"])
    require(model.contract(coupler,contract["thermal_input_sha256"],contract["code_sha256"])==contract,
            "Joint initial material state differs from the published contract")
    log=dataset.evidence/"LIFECYCLE.jsonl"
    verified_sha(log,dataset.pins[str(log)])
    events=ack_events(log)
    for phase in ("PRE","POST"):
        name=f"g{phase.lower()}{tag}.ok"
        p=body["native_POST"]["files"][name]
        event=events[step,phase]
        require(event["sha256"]==p["sha256"] and event["identity"]==p["identity"]
                and event["final"]==str(dataset.work/name) and dataset.read(dataset.work/name).strip()==b"BALLOW=1",
                f"Missing strict {phase} ACK at joint step {step}")

    check=dataset.series[step-1]
    evidence=check["checkpoint"]
    dpf=evidence["readback"]
    frame=model.interval(step)
    payloads=[Path(name) for name,pin in dataset.pins.items() if pin==dpf["payload"]["sha256"] and
              Path(name).parent==dataset.work and Path(name).suffix==".bin"]
    require(len(payloads)==1,"Independent DPF binary evidence is missing or ambiguous")
    independent,_=parse_payload(dataset.read(payloads[0]),nodes=model.mesh.node_count,
                                elements=len(model.conn)+model.rows()[step-1]["face_count"],
                                native_time=float(frame.right_s-frame.left_s))
    require(check["physical_enthalpy_pass"] and check["step"]==step and dpf["PrecKey"]==0
            and dpf["physical_step"]==step and Fraction(dpf["physical_time_s"])==model.interval(step).right_s
            and dpf["nnod"]==len(model.definition.node_ids) and dpf["path_process_solid_topology_verified"] is True,
            "No matching production DPF verification for this joint checkpoint")
    for name,pin in body["native_checkpoint"].items():
        suffix=Path(name).suffix[1:]
        require(all(evidence[suffix][k]==pin[k] for k in ("sha256","identity","bytes")) and
                dataset.pins[str(dataset.work/name)]==pin["sha256"],"Original checkpoint file identity differs")
        verified_sha(dataset.work/name,pin["sha256"])
    state_pin=body["joint_state"]["sha256"]
    state=decode(dataset.read(dataset.work/f"joint{tag}.npz"),state_pin,contract,coupler,step)
    tag_live = vector(dataset.read(dataset.work/f"live{tag}.txt"),len(state.active))
    raw_temp = vector(dataset.read(dataset.work/f"t{tag}.txt"),len(state.temperature_K))
    require(np.isin(tag_live,(-1.,1.)).all() and np.array_equal(tag_live==1.,state.active) and
            np.array_equal(raw_temp.view("<u8"),state.temperature_K.view("<u8")) and
            np.array_equal(independent.view("<u8"),raw_temp.view("<u8")) and
            check["joint_state_sha256"]==state_pin and check["cumulative"]==asdict(state.ledger),
            "Original native fields or cumulative energy differ from the recovered constitutive state")
    return state,coupler


def offline_replay(dataset, step, output):
    state,coupler=restore(dataset,step)
    model=dataset.model
    require(step<dataset.count,"Choose an intermediate checkpoint with a genuine native comparison tail")
    data=[]
    loops=model.process.intervals[step:dataset.count]
    for frame in loops:
        seed=model.physics.seed(state.temperature_K,state.active,frame)
        prepared=coupler.prepare(state,frame.right_s,seed,frame.active)
        solve=model.physics.prepare(frame,state.temperature_K,seed)
        accepted=coupler.advance(prepared,lambda _step,hgen,_trial:solve(hgen))
        state=accepted.state
        original=dataset.frame(frame.index-1)
        nodes=np.unique(model.definition.connectivity[frame.active])
        mask=frame.active & coupler.reactive
        delta_temp=float(np.max(np.abs(state.temperature_K[nodes]-original.fields["temperature"].data[nodes]),initial=0.))
        delta_alpha=float(np.max(np.abs(state.alpha[mask]-original.fields["alpha"].data[mask]),initial=0.))
        ledger=dataset.series[frame.index-1]["cumulative"]
        data.append({"step":frame.index,"time_exact_s":str(frame.right_s),"path_motion_index":frame.motion,
                     "max_temperature_delta_K":delta_temp,"max_alpha_delta":delta_alpha,
                     "max_cumulative_ledger_delta_J":max(abs(v-ledger[k]) for k,v in asdict(state.ledger).items()),
                     "active_match":bool(np.array_equal(original.active,state.active))})
    limit_T,limit_a=native.native_model.LIMITS["global_active_temperature_abs_K"], native.native_model.LIMITS["global_active_alpha_abs"]
    peaks={key:max(row[key] for row in data) for key in ("max_temperature_delta_K","max_alpha_delta","max_cumulative_ledger_delta_J")}
    ok=peaks["max_temperature_delta_K"]<=limit_T and peaks["max_alpha_delta"]<=limit_a and all(row["active_match"] for row in data)
    report={"kind":"NATIVE_CHECKPOINT_STATE_WITH_INDEPENDENT_OFFLINE_TAIL","native_recovery_runs":0,
            "source_index_sha256":dataset.identity,"restored_step":step,"last_compared_step":dataset.count,
            "matches_frozen_reference_limits":ok,"maxima":peaks,"steps":data}
    project.write_exclusive(project.output_directory(output),report)
    return report


def status(candidate,evidence=None):
    from hashlib import sha256
    from ansys_simulation_agent.apdl_platform_phase3.history import sha_file
    from . import continuation

    root=project_path(candidate)
    release=project.load_json(root/"OFFLINE_RELEASE.json")
    release_sha=sha_file(root/"OFFLINE_RELEASE.json")
    key=sha256(f"{release['scope']}:{release_sha}".encode("ascii")).hexdigest().upper()
    claim=smp.CLAIMS/f"{key}.json"
    binding=project.load_json(claim) if claim.is_file() else {}
    require(not binding or (binding["scope"]==release["scope"] and binding["release_sha256"]==release_sha),
            "Wrong registered native start identity")
    if evidence and binding:
        require(project_path(evidence)==project_path(binding["evidence_root"]),"Evidence directory belongs to another launch")
    if release.get("process_policy")==native.POLICY:
        info=native.status(root)
    else:
        info={"start_occupied":bool(binding),"expected_solves":release["expected_solves"],"evidence":binding.get("evidence_root"),
              "committed_POST":0,"engineering":"START_OCCUPIED" if binding else "WAITING_FOR_FORMAL_START"}
    path=evidence or info.get("evidence")
    live=None
    if path:
        location=project_path(path)
        require(location.parent==smp.RUNS,"Not part of the official evidence registry")
        receipt=location/"BATCH_NATIVE_RECEIPT.json"
        pin=location/"NATIVE_EVIDENCE_SHA256_INDEX.json"
        if receipt.is_file():
            if pin.is_file():
                verified_sha(receipt,project.load_json(pin)["files"][str(receipt)])
            live=project.load_json(receipt)
        elif location.is_dir() and not info["start_occupied"]:
            info["engineering"]="PRELAUNCH_AUDIT_OR_RUNTIME_CHECKS"
    action="NATIVE_ACTIVITY_UNPROVEN"
    info["registered_live_event"]=None
    if live is None:
        samples=info.get("last_resource_sample") or {}
        if info["start_occupied"] and samples.get("kernel_active_pids"):
            import psutil
            known=[p for p in samples["kernel_active_pids"] if psutil.pid_exists(p)]
            action="REGISTERED_PID_PRESENT_AWAITING_RECEIPT" if known else "START_CLAIM_WITHOUT_PROVEN_LIVE_JOB"
        else:
            action=info["engineering"]
    else:
        action=live["status"]
        posted=live.get("committed_steps",len(live.get("stages_POST_committed",[])))
        info.update(committed_POST=len(posted) if isinstance(posted,list) else posted,
                    actual_SOLVE=live.get("SOLVE_calls"),final_receipt_status=action,
                    science=live.get("scientific_status",live.get("science")),errors=live.get("failures",{}),
                    safe_drain=live.get("safe_drain"),resource_fault=live.get("resource_fault"),
                    native_completion=live.get("native_completion"))
        job=next((p for p in (location/"JOB_EXIT.json",location/"JOB_EXIT_AFTER_STOP.json") if p.is_file()),None)
        if job is not None:
            facts=project.load_json(job)
            info["controlled_termination_reported"]=facts.get("controlled_termination")
        failures=str(live.get("failures",{}))
        if "FAIL" in action or "BLOCK" in action:
            if any(term in failures for term in ("Cumulative sensible enthalpy failed","Gauss8 cure differs","Temperature differs from the like-discretized")):
                info["observed_failure_domain"]="REPORTED_SCIENCE_GATE"
            elif live.get("resource_fault"):
                info["observed_failure_domain"]="REPORTED_RESOURCE_GATE"
            elif info.get("controlled_termination_reported"):
                info["observed_failure_domain"]="CONTROLLED_TERMINATION_RECORDED"
            elif failures not in ("{}", "None"):
                info["observed_failure_domain"]="CONSULT_ORIGINAL_ENGINEERING_FAILURE_DETAILS"
    if release.get("process_policy")==continuation.POLICY:
        eligibility="SIGNED_BOUNDED_NATIVE_CONTINUATION" if not binding else "CONTINUATION_START_ALREADY_OCCUPIED"
    elif release.get("process_policy")==native.POLICY:
        checkpoints=live.get("recovery_points",[]) if live else []
        eligibility="COMMITTED_JOINT_CHECKPOINT_AVAILABLE" if checkpoints else "NO_COMMITTED_CHECKPOINT_PROVEN"
    else:
        eligibility="SIGNED_FIXED_CLOCK_RESUMPTION" if release.get("resume") and not binding else "NO_UNUSED_RECOVERY_WINDOW"
    return info|{"observed_state":action,"controller_stop_callback":"NO_SIGNED_COOPERATIVE_CONTROL_ENDPOINT",
                  "checkpoint_eligibility":eligibility}
