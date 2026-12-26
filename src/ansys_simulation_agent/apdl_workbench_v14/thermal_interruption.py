"""Qualify durable joint POSTs after an interruption without a native receipt."""

from contextlib import closing
from dataclasses import asdict
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_bpr_r2.logs import Capture, StreamingLogs
from ansys_simulation_agent.apdl_bpr_r2.reader import protected_input
from ansys_simulation_agent.apdl_bpr_r3.progress import native_counts
from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase2 import state as journal
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase4 import checkpoint
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.evidence import read_handle
from ansys_simulation_agent.apdl_platform_smp.surface_run import vector
from ansys_simulation_agent.apdl_workbench import project
from ansys_simulation_agent.apdl_workbench_v11 import recovery

from . import native_data, thermal_convergence


POLICY = "V14_DURABLE_JOINT_POST_AFTER_INTERRUPTION_WITHOUT_TERMINAL_RECEIPT_V1"
TERMINAL = ("BATCH_NATIVE_RECEIPT.json","NATIVE_EVIDENCE_SHA256_INDEX.json","JOB_EXIT.json","JOB_EXIT_AFTER_STOP.json")


def snapshot(lease,path,limit=128<<20):
    with protected_input(lease,path,limit) as (handle,info):
        raw,pin = read_handle(lease.api,handle,info.size,retain_bytes=True)
        return raw,{"sha256":pin,"identity":list(info.identity),"bytes":info.size}


def original(candidate,evidence):
    root,location = project_path(candidate),project_path(evidence)
    smp.configure(root)
    require(location.parent==smp.RUNS and not any((location/name).exists() for name in TERMINAL),
            "源运行已有正式终态，须按原有正式回执路径复核")
    meta = thermal_convergence.verify(root)
    stamp = sha_file(root/"OFFLINE_RELEASE.json")
    claim = project.load_json(location/"NATIVE_LAUNCH_CONSUMED.json")
    binding = claim["binding"]
    key = sha256(f"{meta['scope']}:{stamp}".encode("ascii")).hexdigest().upper()
    path = project_path(claim["path"])
    require(path==smp.CLAIMS/(key+".json") and binding["state"]=="START_OCCUPIED_NON_RELEASABLE"
            and binding["evidence_root"]==str(location) and binding["release_sha256"]==stamp
            and binding["entry_sha256"]==sha_file(root/"batch_entry.py") and binding["scope"]==meta["scope"],
            "中断证据无法绑定实际启动登记")
    from structural_approval import validate_human_record
    from windows_path_guard import RootLease

    with closing(RootLease(smp.CLAIMS)) as lease:
        require(json.loads(journal.locked_read(lease,path,{**claim,"bytes":path.stat().st_size}))==binding,
                "不可重复启动登记内容异常")
    validate_human_record(binding,meta["scope"],meta["version"],binding["entry_sha256"],stamp)
    work = Path(binding["work"]).resolve(strict=True)
    require(work==Path(binding["work"]) and work.parent==storage.storage_paths().mapdl_run_root.resolve()
            and project.load_json(location/"STORAGE_GUARD.json")["run_location"]==str(work),
            "中断工作区与原储存隔离记录不匹配")
    return root,location,meta,stamp,claim,work


def committed_extent(events):
    posts = sorted(step for step,phase in events if phase=="POST")
    pres = sorted(step for step,phase in events if phase=="PRE")
    require(posts and posts==list(range(1,len(posts)+1)) and pres in (posts,posts+[len(posts)+1]),
            "持久化 PRE/POST ACK 时间线缺号")
    return len(posts),len(pres)


def resource_review(samples, caps, observation, last_post):
    require(len(samples)>1,"缺少运行期资源采样")
    last = samples[-1]
    gaps = [r["sample_monotonic_s"]-l["sample_monotonic_s"] for l,r in zip(samples,samples[1:])]
    maxima = {key:max(row[key] for row in samples) for key in
              ("owned_rss_bytes","controller_rss_bytes","work_and_evidence_bytes","resource_snapshot_seconds")}
    require(all(0<gap<caps["sample_freshness_seconds"] for gap in gaps)
            and maxima["resource_snapshot_seconds"]<caps["sample_freshness_seconds"]
            and maxima["owned_rss_bytes"]<=caps["owned_rss_bytes"]
            and maxima["controller_rss_bytes"]<=caps["controller_rss_bytes"]
            and maxima["work_and_evidence_bytes"]<=caps["working_bytes"]
            and 0<=last["sample_monotonic_s"]-last_post["monotonic_ns"]/1e9<caps["sample_freshness_seconds"],
            "已持久化的资源样本不满足签名硬门")
    require(sorted(last["kernel_active_pids"])==sorted(observation["old_job_pid_sample"])
            and observation["old_pids_seen_now"]==[] and observation["active_native_seen_now"]==[],
            "源作业活动进程仍在，或原 PID 证据不符")
    return maxima | {"samples":len(samples),"max_persisted_gap_s":max(gaps)}


def raw_diagnostics(work,lease,caps,steps,pins):
    scanner = StreamingLogs(work,caps["log_review_bytes"],steps)
    scanner.discover()
    for name,size in scanner.observed_sizes.items():
        path = work/name
        if size==0:
            require(lease.check(path).size==0,"空原生日志在复核期间改变")
            pins[str(path)] = sha_file(path)
            continue
        raw,proof = snapshot(lease,path,caps["log_review_bytes"])
        pins[str(path)] = proof["sha256"]
        for line in raw.splitlines(keepends=True):
            require(line.endswith(b"\n"),f"原始诊断末尾未写完 {name}")
        capture = Capture(tuple(proof["identity"]))
        scanner.consume(name,capture,raw)
        require(not capture.pending,"原生诊断包含未提交字节")
    require(not (scanner.hard_count or scanner.unknown_count or scanner.warning_count or scanner.warning_totals)
            and not scanner.eof,"原始诊断存在异常，不能作为中断恢复源")
    counts = native_counts(work/"batch2a.out",caps["log_review_bytes"],lease=lease,work_limit=caps["working_bytes"])
    require(counts["native_output_complete_scan"] and not counts["native_run_completed_footer"]
            and counts["native_progress_sha256"]==pins[str(work/"batch2a.out")],
            "中断前原生日志进度无法独立核对")
    return counts


def capture(candidate,evidence,observation_path,output):
    root,location,meta,stamp,claim,work = original(candidate,evidence)
    observation_path = project_path(observation_path)
    observation = project.load_json(observation_path)
    from io_validation import parse_lmstat
    from windows_path_guard import RootLease

    query = observation["lmutil"]
    license_state = parse_lmstat("\n".join(query["lines"]),query["exit_code"],query["argv"])
    require(observation["source_release"]==stamp and license_state["in_use"]==0,
            "实际许可证回收未核实")
    require(project.load_json(location/"JOINT_PRELAUNCH_INTEGRITY.json")==
            {"status":"PASS","files":meta["runtime_inputs"],
             "scope":"Signed live runtime, configuration, licensing, and compact independent native readback inputs",
             "retired_test_payloads_required":False},"源运行的正式预检记录与签名依赖不同")
    life = location/"LIFECYCLE.jsonl"
    ack = journal.ack_events(life)
    count,prepared_through = committed_extent(ack)
    require(count<prepared_through<=meta["expected_solves"],"缺少中断边界之后的原始 PRE 证据")
    pins = {str(p):sha_file(p) for p in (
        root/"OFFLINE_RELEASE.json",root/"batch_entry.py",Path(claim["path"]),observation_path,
        location/"JOINT_CONTRACT.json",location/"NATIVE_LAUNCH_CONSUMED.json",location/"JOINT_PRELAUNCH_INTEGRITY.json",
        location/"STORAGE_GUARD.json",location/"RESOURCE_SAMPLES.jsonl",life)}
    events = [json.loads(line) for line in life.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")]
    child = {e["parent_step"]:e["parent_commit"] for e in events if e["event"]=="JOINT_INPUT_PREPARED"}
    coords = {e["physical_step"]:e for e in events if e["event"]=="THERMAL_PRE_SOLVE_COORDINATES_VERIFIED"}
    samples = [json.loads(line) for line in (location/"RESOURCE_SAMPLES.jsonl").read_bytes().splitlines()]
    resources = resource_review(samples,meta["resources"],observation,ack[count,"POST"])
    model,coupler = thermal_convergence.load_model(root,meta)
    contract = project.load_json(location/"JOINT_CONTRACT.json")
    require(contract==model.contract(coupler,meta["model"]["payload_sha256"],meta["code"]),
            "中断前的真实材料合同与签名模型不同")
    contract_sha = checkpoint.identity(contract)
    marks = sorted(n for n in model.checkpoints if n<=count)
    require(marks and sorted(coords)==marks,"周期原生坐标证据不完整")
    claim_pin = {k:claim[k] for k in ("path","identity","sha256")}
    check_details = []
    with closing(RootLease(work)) as lease:
        counts = raw_diagnostics(work,lease,meta["resources"],meta["expected_solves"],pins)
        require(counts["native_solve_started"]==counts["native_solve_converged"]==prepared_through,
                "原生 SOLVE 与中断边界不一致")

        def retained(name,pin):
            path = work/name
            data = journal.locked_read(lease,path,pin)
            pins[str(path)] = pin["sha256"]
            return data

        for step in range(1,count+1):
            tag = model.tag(step)
            path = work/f"joint_commit{tag}.json"
            commit_raw,stamp_commit = snapshot(lease,path)
            parent_sha = pins.get(str(work/f"joint_commit{model.tag(step-1)}.json"))
            pins[str(path)] = stamp_commit["sha256"]
            commit = json.loads(commit_raw)
            record = commit["native_POST"]
            frame = model.interval(step)
            require(stamp_commit["sha256"]==child[step] and commit["parent_commit_sha256"]==parent_sha
                    and commit["status"]=="POST_ACK_COMMITTED" and commit["physical_step"]==record["step"]==step
                    and commit["creator_release_sha256"]==stamp and commit["contract_sha256"]==contract_sha
                    and Fraction(commit["physical_time_s"])==frame.right_s and record["claim"]==claim_pin
                    and record["work"]==str(work) and record["work_identity"]==list(lease.root.identity),
                    f"中断前第 {step} 步的联合提交来源不一致")
            for phase in ("PRE","POST"):
                name = f"g{phase.lower()}{tag}.ok"
                pin,event = record["files"][name],ack[step,phase]
                require(event["root_identity"]==list(lease.root.identity) and event["final"]==str(work/name)
                        and all(pin[k]==event[k] for k in ("identity","sha256"))
                        and retained(name,pin).strip()==b"BALLOW=1",f"第 {step} 步缺少正式原子 {phase}")
            contents = {name:retained(name,pin) for name,pin in record["files"].items() if name.endswith((".npz",".txt",".json"))}
            ledger = json.loads(contents[f"dual{tag}.json"])
            retained(f"joint{tag}.npz",commit["joint_state"])
            for name,pin in ledger["pre_native_inputs"].items():
                retained(f"{name}{tag}.txt",pin)
            surfaces = ledger["native_surfaces"]
            for stub,field in (("sid","native_surface_ids"),("area","native_area"),("flux","native_heat_rate")):
                retained(f"{stub}{tag}.txt",surfaces[field])
            require(ledger["physical_enthalpy_pass"] and ledger["step"]==step
                    and ledger["born_elements"]==int(frame.born.sum()) and ledger["active_elements"]==int(frame.active.sum())
                    and set(commit["native_checkpoint"])==({f"check{tag}.db",f"check{tag}.rth"} if step in marks else set()),
                    "源运行的实际出生、活动量及原生检查点不完整")
            if step in marks:
                for name,pin in commit["native_checkpoint"].items():
                    retained(name,pin)
                proof = ledger["checkpoint"]["readback"]
                require(proof["coordinate_readback"]["max_abs_difference_m"]==coords[step]["max_abs_difference_m"]==0.,
                        "原生 RTH 及求解前节点坐标不一致")
                saved = list(work.glob(f"resident_*_{proof['sequence']:02}.bin"))
                require(len(saved)==1,"原生 DPF 回读载荷缺失或不唯一")
                retained(saved[0].name,proof["payload"])
                check_details.append({"step":step,"DB_RTH":commit["native_checkpoint"],"coordinate_readback":proof["coordinate_readback"]})
        tag = model.tag(prepared_through)
        export = [work/f"post{tag}.flag",work/f"t{tag}.txt"]
        data = [snapshot(lease,p) for p in export]
        require(data[0][0].strip()==f"POST_READY_{tag}".encode("ascii")
                and not (work/f"gpost{tag}.ok").exists(),"最后原生导出与 POST 边界不符")
        vector(data[1][0],model.mesh.node_count)
        pins.update({str(p):row[1]["sha256"] for p,row in zip(export,data,strict=True)})

    source = Source(root,location,stamp,work,pins,count,meta=meta,model=model)
    state,coupler = recovery.restore(source,marks[-1])
    overlap = replay_tail(source,state,coupler)
    terminal = source.series[-1]
    field,joint = source._arrays(count)
    require(np.array_equal(field["active"],model.interval(count).active)
            and np.array_equal(joint["born_step"][field["active"]],model.definition.first_active_step[field["active"]]),
            "中断前最后提交的出生状态不符")
    numbers = {"source_release_sha256":stamp,"source_candidate":str(root),"source_evidence":str(location),
               "source_work":str(work),"source_native_receipt":None,"source_job_closeout":"NOT_PROVEN",
               "status":POLICY,"qualification_pending":"INDEPENDENT_NATIVE_CHECKPOINT_REREAD",
               "persisted_POST_steps":count,"native_SOLVE_converged":counts["native_solve_converged"],
               "last_exported_uncommitted_step":prepared_through,"checkpoint_step":state.step,
               "checkpoint_time_s":str(state.time_s),"last_POST_time_s":terminal["physical_time_s"],
               "files":pins,"source_claim":claim,"native_progress":counts,"native_checkpoint_evidence":check_details,
               "independent_offline_overlap":overlap,
               "observed_license":license_state,"observed_resources":resources,
               "observed_interruption_context":str(observation_path),
               "maximum_POST_temperature_difference_K":max(x["temperature_comparison"]["max_active_global_reference_abs_K"]
                                                         for x in source.series),
               "maximum_POST_alpha_difference":max(x["global_alpha_difference"] for x in source.series),
               "no_new_MAPDL_launches":True,"historical_engineering_exit_codes":"NOT_PROVEN"}
    return qualify(source,state,output,numbers)


class Source(native_data.Dataset):
    """Read the separately audited POST prefix without inventing an engine receipt."""

    def __init__(self,root,location,stamp,work,pins,count,*,meta=None,model=None):
        self.candidate,self.evidence,self.release_sha,self.work = root,location,stamp,work
        self.key,self.identity,self.pins,self.count = root.name,stamp,pins,count
        self.release = meta if meta is not None else thermal_convergence.verify(root)
        self.model = model if model is not None else thermal_convergence.load_model(root,self.release)[0]
        self.points = []
        self._append(1,count,work,pins,stamp,None,self.model.checkpoints)
        self.chain = [point.record for point in self.points]
        self.series = [point.ledger for point in self.points]


def replay_tail(source,state,coupler):
    model,limits = source.model,source.release["science_limits"]
    comparison = []
    for step in range(state.step+1,source.count+1):
        frame = model.interval(step)
        seed = model.physics.seed(state.temperature_K,state.active,frame)
        prep = coupler.prepare(state,frame.right_s,seed,frame.active)
        solve = model.physics.prepare(frame,state.temperature_K,seed)
        accepted = coupler.advance(prep,lambda _step,hgen,_trial:solve(hgen))
        state = accepted.state
        field,joint = source._arrays(step)
        nodes,reactive = np.unique(model.definition.connectivity[frame.active]), frame.active & coupler.reactive
        error_T = float(np.max(np.abs(state.temperature_K[nodes]-field["temperature_K"][nodes])))
        error_alpha = float(np.max(np.abs(state.alpha[reactive]-joint["alpha"][reactive]),initial=0.))
        ledger = source.series[step-1]["cumulative"]
        error_ledger = max(abs(v-ledger[k]) for k,v in asdict(state.ledger).items())
        require(np.array_equal(field["active"],state.active) and np.array_equal(joint["born_step"],state.born_step)
                and error_T<=limits["global_active_temperature_abs_K"] and error_alpha<=limits["global_active_alpha_abs"]
                and error_ledger<=limits["energy_abs_floor_J"]+limits["cumulative_enthalpy_relative"]*model.energy_scale(state.ledger),
                "检查点后的独立温度、化学状态或能量回放超过原门限")
        comparison.append({"step":step,"temperature_difference_K":error_T,
                           "alpha_difference":error_alpha,"ledger_difference_J":error_ledger})
    return comparison


def qualify(source,state,output,numbers):
    from ansys.dpf import core as dpf
    from windows_path_guard import RootLease
    from ansys_simulation_agent.apdl_workbench_v13.production_runtime import mesh_proof

    tag = source.model.tag(state.step)
    rth,db = (source.work/f"check{tag}.{e}" for e in ("rth","db"))
    archived = source.series[state.step-1]["checkpoint"]["readback"]
    server = dpf.start_local_server(ansys_path=str(__import__("ansys_simulation_agent.portable",fromlist=["ANSYS"]).ANSYS),
        config=dpf.AvailableServerConfigs.InProcessServer,as_global=False,use_docker_by_default=False,
        use_pypim_by_default=False,context=dpf.AvailableServerContexts.entry)
    try:
        with closing(RootLease(source.work)) as lease, protected_input(lease,rth,512<<20), protected_input(lease,db,512<<20):
            for item in (rth,db):
                verified_sha(item,source.pins[str(item)])
            worker_model = dpf.Model(dpf.DataSources(str(rth),server=server),server=server)
            try:
                geom = mesh_proof(worker_model,rth,source.candidate,source.release["files"][str(source.candidate/"NATIVE_MESH.json")])
                result = worker_model.results.temperature().eval()
                ids = np.asarray(result[0].scoping.ids,dtype=np.int64)
                order = np.argsort(ids)
                actual_time = float(worker_model.metadata.time_freq_support.time_frequencies.data[0])
                require(len(result)==1 and result.get_label_space(0)["time"]==1 and server.version=="9.1"
                        and abs(actual_time-archived["native_time_s"])<=math.ulp(actual_time)
                        and np.array_equal(ids[order],source.model.definition.node_ids)
                        and np.array_equal(np.asarray(result[0].data,dtype=np.float64)[order].view("<u8"),
                                           state.temperature_K.view("<u8")),"中断后原生 RTH 温度及网格独立回读不符")
            finally:
                worker_model.metadata.release_streams()
    finally:
        server.release()
    result = numbers | {"qualification_pending":None,
        "post_interruption_checkpoint_reread":{"DPF":"9.1","temperature_bitwise":True,"native_time_s":actual_time,**geom}}
    project.write_exclusive(project_path(output),result)
    return result
