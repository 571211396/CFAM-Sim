"""Resume an authenticated variable-clock thermochemical state in a new run."""

from pathlib import Path
from dataclasses import asdict
import json
import shutil

import numpy as np

from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file
from ansys_simulation_agent.apdl_platform_phase6 import native_release
from ansys_simulation_agent.apdl_platform_smp.surface import save_lines
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_workbench import native, project
from ansys_simulation_agent.apdl_workbench_v11 import continuation as replay, recovery
from ansys_simulation_agent.apdl_workbench_v13 import production_recovery, production_resume
from ansys_simulation_agent.apdl_platform_production import accepted_recovery

from . import joint_store, native_data, release, runtime


PREFIX = "wb14_continue_"
POLICY = "WORKBENCH_V14_COMMITTED_JOINT_STATE_CONTINUATION_V1"
LIMITS = replay.OVERLAP_LIMITS
ENTRY = release.ENTRY.replace("apdl_workbench_v14.release","apdl_workbench_v14.continuation")


def source_data(candidate, evidence, index, checkpoint_step, last, pressure=None):
    from . import radiation_revision

    adapter = radiation_revision if Path(candidate).name.startswith(radiation_revision.PREFIX) else release
    source = native_data.Dataset(candidate,evidence,index,adapter=adapter)
    smp.configure(source.candidate)
    require(1<=checkpoint_step<=source.count and checkpoint_step<last<=source.model.steps,
            "请选择有效的已提交检查点和继续窗口")
    raw = source.receipt
    if source.count == source.model.steps:
        require(not pressure and last-checkpoint_step<=12 and raw["safe_drain"] and not raw["failures"]
                and raw["native_completion"]=="WINDOW_COMPLETE"
                and raw["scientific_status"]=="FULL_PROCESS_JOINT_SCIENCE_VERIFIED","已完成通道仅允许不超过 12 步的同线程验证")
    else:
        # The production continuation gate already has evidence for this specific
        # resource-monitor stop. Science/data failures cannot use this route.
        fault = production_resume.FAULT
        require(pressure and raw["native_completion"]=="NOT_PROVEN" and raw["status"]=="FAIL_OR_BLOCKED"
                and raw["resource_fault"]==fault and raw["failures"].keys()=={"run"} and fault in raw["failures"]["run"]["detail"]
                and raw["shutdown"]=="CONTROLLED_TERMINATION" and raw["safe_drain"] is False
                and checkpoint_step==max(s for s in source.model.checkpoints if s<=source.count)
                and last==source.model.steps,"父运行未满足签名资源硬停、最近检查点或续算范围")
        drain = json.loads(source.read(source.evidence/"JOB_EXIT_AFTER_STOP.json"))
        require(drain["controlled_termination"] and drain["job_drained_and_retained_processes_signalled"]
                and drain["all_kernel_member_exit_codes_proven"] and drain["inspection_error"] is None
                and drain["kernel_active_count"]==drain["kernel_terminated_for_limit_count"]==0,
                "回收进程的 Job 排空和退出证明不足")
        licenses = raw["licenses"]
        _,before,_ = accepted_recovery.authenticated_license(source.evidence,"PRELAUNCH",licenses["before"],source.pins)
        _,after,_ = accepted_recovery.authenticated_license(source.evidence,"POSTRUN",licenses["after"],source.pins)
        require(licenses["before"]==licenses["after"] and licenses["after"]["in_use"]==0
                and before["finished_monotonic_ns"]<drain["termination_requested_monotonic_ns"]<after["started_monotonic_ns"],
                "续算前置许可证归还证据不齐")
        for phase in ("PRELAUNCH","POSTRUN"):
            audit = json.loads(source.read(source.evidence/f"JOINT_{phase}_INTEGRITY.json"))
            require(audit["status"]=="PASS" and audit["files"]==source.release["runtime_inputs"],
                    "父运行冻结输入保护未证明")
        production_resume.pressure_proof(project_path(pressure),source,source.model.resources)
    state,coupler = recovery.restore(source,checkpoint_step)
    return source,state,coupler


def binding(source, point, last, pressure):
    tag = source.model.tag(point)
    return {"candidate":str(source.candidate),"evidence":str(source.evidence),"index_sha256":source.identity,
            "checkpoint_step":point,"last_step":last,"prior_formal_through":source.count,
            "checkpoint_commit_sha256":source.pins[str(source.work/f"joint_commit{tag}.json")],
            "release_sha256":source.release_sha,"resource_pressure":pressure}


def bound_source(meta):
    parent = meta["resume"]
    pressure = parent["resource_pressure"]
    source,state,coupler = source_data(parent["candidate"],parent["evidence"],parent["index_sha256"],
            parent["checkpoint_step"],parent["last_step"],pressure["path"] if pressure else None)
    require(binding(source,state.step,parent["last_step"],pressure)==parent,"联合检查点来源变化")
    return source,state,coupler


def load_model(root, meta):
    source,state,coupler = bound_source(meta)
    source.model.recovery_inputs = source,state
    return source.model,coupler


def decks_and_rows(model, first, last):
    original = tuple(model.checkpoints)
    marks = tuple(sorted({first,last,*(n for n in original if first<=n<=last)}))
    model.checkpoints = marks
    model.__dict__.pop("schedule_rows",None)
    try:
        decks = production_recovery.replay_decks(model,first,last)
        rows = model.rows()
    finally:
        model.checkpoints = original
        model.__dict__.pop("schedule_rows",None)
    radiant_files = {line.split(",")[1]+".inp" for commands in decks.values()
                    for line in commands if line.startswith("/INPUT,rad_group")}
    return {name:commands for name,commands in decks.items() if not name.startswith("rad_group") or name in radiant_files},rows,marks


def review_overlap(source, accepted, seed, native_hgen, policy):
    state = accepted.state
    step = state.step
    tag = source.model.tag(step)
    field,joint = source._arrays(step)
    original = source.series[step-1]
    require(np.array_equal(field["active"],state.active) and np.array_equal(joint["born_step"],state.born_step)
            and np.array_equal(joint["alpha_at_birth"],state.alpha_at_birth,equal_nan=True)
            and str(state.time_s)==original["physical_time_s"],"续算重叠的活动域、出生及物理时间不同")
    live = np.unique(source.model.definition.connectivity[state.active])
    reactive = np.isfinite(joint["alpha"])
    require(np.array_equal(reactive,np.isfinite(state.alpha))
            and np.allclose(source.read_applied_hgen(step),native_hgen,rtol=policy.load_readback_relative,
                            atol=policy.load_readback_abs_W_m3),"续算固化有效域或原生 HGEN 不一致")

    def delta(a,b):
        return float(np.max(np.abs(a-b),initial=0.))

    errors = {"temperature_K":delta(field["temperature_K"][live],state.temperature_K[live]),
        "initial_temperature_K":delta(field["seed_K"][live],seed[live]),
        "alpha":max(delta(joint["alpha"][reactive],state.alpha[reactive]),
                    delta(joint["alpha_left"][reactive],accepted.alpha_left[reactive])),
        "alpha_rate_s_inv":delta(joint["alpha_rate_s_inv"][reactive],state.alpha_rate_s_inv[reactive]),
        "point_reaction_J":delta(joint["reaction_energy_J_by_point"][state.active],accepted.reaction_energy_J_by_point[state.active]),
        "increment_ledger_J":max(abs(v-original["increment"][k]) for k,v in asdict(accepted.energy_increment).items()),
        "cumulative_ledger_J":max(abs(v-original["cumulative"][k]) for k,v in asdict(state.ledger).items())}
    require(all(value<=LIMITS[key] for key,value in errors.items()),f"同线程续算联合重叠超限 {errors}")
    return {"step":step,"physical_time_s":str(state.time_s),"errors":errors,"limits":LIMITS,
            "original_commit_sha256":source.pins[str(source.work/f"joint_commit{tag}.json")]}


def window(model,work,rows,limit,logs,worker,meta,digest,coupler,contract,reference):
    from signed_workbench_window import ProcessWindow

    source,state = model.recovery_inputs
    end = meta["window"]["last"]
    first = state.step+1
    readback = runtime.BoundaryReadback
    if source.release.get("surface_reference_method"):
        from .surf152_reference import NodalFilmReadback
        readback = NodalFilmReadback

    class Resume(readback,ProcessWindow):
        def accept_post(self,monitor,path,data,pin,row):
            seconds = super().accept_post(monitor,path,data,pin,row)
            if self.step<=source.count:
                accepted = self.pending
                if self.case.doc["mode"] in project.CURE_MODES:
                    evidence = review_overlap(source,accepted,self.seed,self.native["nhgen"][0],coupler.policy)
                else:
                    evidence = production_recovery.compare_overlap(source,accepted.state,self.seed,accepted.energy_increment)
                target = self.work/f"overlap{self.case.tag(self.step)}.json"
                project.write_exclusive(target,evidence)
                monitor.publish(target,"CHECKED_NATIVE_SAME_THREAD_JOINT_OVERLAP")
                self.overlap.append(evidence)
            return seconds

        def final_science(self):
            report = super().final_science()
            require([record["step"] for record in self.overlap]==list(range(first,min(end,source.count)+1)),
                    "联合恢复没有完成规定的连续原生重叠核对")
            return report | {"resume_binding":meta["resume"],"same_thread_overlap":self.overlap,
                             "boundary_energy_J":runtime.boundary_totals(self)}

    case = production_recovery.ReplayCase(model,end,meta["checkpoint_steps"],meta["resources"])
    result = Resume(case,work,rows[:end],limit,logs,worker,meta,digest,coupler,contract,reference)
    require(result.joint.parent_identity==state.parent_identity,"联合续算合同与实际检查点不同")
    result.joint,result.step = state,first
    result.records = [record["native_POST"]|{"commit_sha256":source.pins[
        str(source.work/f"joint_commit{model.tag(step)}.json")]} for step,record in enumerate(source.chain[:state.step],1)]
    result.receipts = list(source.series[:state.step])
    result.overlap = []
    return result


def engine(body):
    from . import radiation_revision

    loader = radiation_revision if "apdl_workbench_v14.radiation_revision import load_model, WORKER" in body else release
    runtime_name = "surf152_reference" if loader is radiation_revision else "runtime"
    return native_release.substitute(body,(
        (f"from {loader.__name__} import load_model, WORKER",
         "from ansys_simulation_agent.apdl_workbench_v14.release import WORKER\n"
         "from ansys_simulation_agent.apdl_workbench_v14.continuation import load_model"),
        (f"from ansys_simulation_agent.apdl_workbench_v14.{runtime_name} import window as ProcessWindow",
         "from ansys_simulation_agent.apdl_workbench_v14.continuation import window as ProcessWindow"),
        ("locked_reference(root, release)","locked_reference(Path(release['resume']['candidate']), release)"),
        ('operator.joint.step == release["expected_solves"]','operator.joint.step == operator.last'),
        ('report["committed_steps"] = operator.joint.step',
         'report["committed_global_step"] = operator.joint.step\n'
         '                    report["committed_steps"] = operator.joint.step - release["window"]["first"] + 1'),
    ),"联合恢复入口与有界物理钟")


def source_pins(source, point, last, archive, pressure):
    pins = production_recovery.source_files(source,source.release,point,min(last,source.count))
    pins.update(replay.source_pins(source,point,min(last,source.count)))
    for key in ("rth","db","temperature"):
        pins[archive[key]["path"]] = archive[key]["sha256"]
    if pressure:
        pins[pressure["path"]] = pressure["sha256"]
    pins[str(Path(__file__).resolve())] = sha_file(__file__)
    pins[str(Path(native_data.__file__).resolve())] = sha_file(native_data.__file__)
    return pins


def publish(candidate,evidence,index,checkpoint_step,last,pressure_path=None):
    source,state,_ = source_data(candidate,evidence,index,checkpoint_step,last,pressure_path)
    policy = production_resume.pressure_proof(project_path(pressure_path),source,source.model.resources) if pressure_path else None
    parent = binding(source,state.step,last,policy)
    first = state.step+1
    decks,rows,marks = decks_and_rows(source.model,first,last)
    archive = production_resume.opening_archive(source,state.step,source.model.resources["DPF_read_seconds"])
    case = production_recovery.ReplayCase(source.model,last-first+1,marks,source.model.resources)
    budget = production_recovery.replay_budget(case,decks,first,last,source.model.resources)
    reserve = joint_store.state_budget(source.model,first,last,marks)
    require(budget["conditional_working_estimate_bytes"]+archive["archive_bytes"]+reserve<=source.model.resources["working_bytes"],
            "联合恢复的数据和 DPF 读取超出签名预算")
    stamp = project.identity({"parent":parent,"policy":sha_file(__file__)})[:12].lower()
    name = PREFIX+stamp
    root = smp.CANDIDATES/name
    if root.is_dir():
        verify(root)
        return root
    with release.staging("continuation") as stage:
        (stage/"thermal").mkdir()
        (stage/"config").mkdir()
        for filename in ("atomic_ack.py",native.WINDOW,native.WORKER,"NATIVE_MESH.json"):
            shutil.copyfile(source.candidate/filename,stage/filename)
        (stage/"batch_entry.py").write_text(ENTRY,encoding="ascii")
        (stage/"config/ack_case.toml").write_text(f"[numerical]\nmax_steps = {last}\n",encoding="ascii")
        adapted = engine((source.candidate/native_release.ENGINE).read_text("utf-8"))
        compile(adapted,native_release.ENGINE,"exec")
        (stage/native_release.ENGINE).write_text(adapted,encoding="utf-8",newline="\n")
        for filename,lines in decks.items():
            save_lines(stage/"thermal"/filename,lines)
        project.write_exclusive(stage/"thermal/STEP_EQUIVALENCE.json",rows)
        live = source_pins(source,state.step,last,archive,policy)
        meta = source.release|release.identity(name,release.STATUS,POLICY)|{"resume":parent,
            "expected_solves":last-first+1,"checkpoint_steps":list(marks),"archive_preflight":archive,
            "window":{"first":first,"last":last,"global_steps":source.model.steps},"overlap_limits":LIMITS,
            "resource_estimate":budget,"storage_class":budget["storage_class"],"runtime_inputs":live,
            "additional_joint_history_bytes":reserve}
        release.commit(stage,root,meta,live)
    verify(root)
    return root


def verify(path):
    root = project_path(path)
    meta = release.verify_inventory(root)
    require(root.name.startswith(PREFIX) and meta["process_policy"]==POLICY and meta["overlap_limits"]==LIMITS,
            "签名联合恢复协议不一致")
    source,state,_ = bound_source(meta)
    first,last = state.step+1,meta["resume"]["last_step"]
    decks,rows,marks = decks_and_rows(source.model,first,last)
    originals = ("model","backend","resources","science_limits","closeout_policy","code","reference_files")
    require(all(meta.get(name)==source.release.get(name) for name in originals)
            and meta["window"]=={"first":first,"last":last,"global_steps":source.model.steps}
            and meta["expected_solves"]==last-first+1 and meta["checkpoint_steps"]==list(marks)
            and (root/"thermal/STEP_EQUIVALENCE.json").read_bytes()==project.encoded(rows)
            and {p.name:p.read_text("ascii").splitlines() for p in (root/"thermal").glob("*.inp")}==decks
            and project.load_json(root/"SINGLE_RUN_REQUEST.json")["standalone_approval_json"]==native_release.approval(root,meta),
            "续算载荷、科学合同、时钟或授权范围不一致")
    return meta


def entry(path, options=None):
    return release.entry(path,options,verify_candidate=verify)
