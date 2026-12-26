"""Signed, bounded same-thread replay from a real production POST checkpoint."""

import argparse
from dataclasses import asdict
from fractions import Fraction
from io import BytesIO
from pathlib import Path
import shutil
from uuid import uuid4

import numpy as np

from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase6 import native_release
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.surface import save_lines
from ansys_simulation_agent.apdl_workbench import native, project
from ansys_simulation_agent.apdl_workbench_v11 import continuation, recovery

from . import production_model, track_release


PREFIX = "wb13_substrate_replay_"
POLICY = "WORKBENCH_SUBSTRATE_PRODUCTION_SAME_THREAD_CHECKPOINT_REPLAY_V1"
ENTRY = track_release.PRODUCTION_ENTRY.replace("apdl_workbench_v13.track_release","apdl_workbench_v13.production_recovery")
LIMITS = {k:continuation.OVERLAP_LIMITS[k] for k in
          ("temperature_K","initial_temperature_K","increment_ledger_J","cumulative_ledger_J")}


def source_of(binding):
    from . import post, result_cleanup

    candidate,evidence = map(project_path,(binding["candidate"],binding["evidence"]))
    source = post.Dataset(candidate,evidence,binding["index_sha256"])
    verified_sha(candidate/"OFFLINE_RELEASE.json",binding["release_sha256"])
    report_path = evidence/"BATCH_NATIVE_RECEIPT.json"
    verified_sha(report_path,source.pins[str(report_path)])
    report = project.load_json(report_path)
    first,last = binding["start_checkpoint"],binding["last_step"]
    require(getattr(source.model,"production",False) and source.count==source.model.steps
            and result_cleanup.detached(report) and type(first) is type(last) is int
            and first in source.model.checkpoints and 1<=last-first<=12 and last<=source.count,
            "恢复对照需要完成并安全退出的同一生产候选、已认证的检查点及至多 12 步原生重叠")
    tag = source.model.tag(first)
    require(source.pins[str(source.work/f"joint_commit{tag}.json")]==binding["commit_sha256"],
            "申请绑定的正式检查点发生变化")
    state,coupler = recovery.restore(source,first)
    require(state.step==first and state.time_s==source.model.interval(first).right_s,
            "实际检查点的物理时钟不一致")
    return source,state,coupler


def load_model(root,release):
    source,state,coupler = source_of(release["resume"])
    source.model.recovery_source = source,state
    return source.model,coupler


def compare_overlap(source,state,seed,increment):
    tag = source.model.tag(state.step)
    with np.load(BytesIO(source.read(source.work/f"field{tag}.npz")),allow_pickle=False) as fields:
        require(np.array_equal(state.active,fields["active"])
                and np.array_equal(fields["born"],source.model.interval(state.step).born)
                and Fraction(str(fields["physical_time_s"]))==state.time_s,
                "恢复步的活动域、单元出生或物理时间不同")
        nodes = np.unique(source.model.definition.connectivity[state.active])
        temp = float(np.max(np.abs(state.temperature_K[nodes]-fields["temperature_K"][nodes]),initial=0.))
        inherited = float(np.max(np.abs(seed[nodes]-fields["seed_K"][nodes]),initial=0.))
    history = source.series[state.step-1]
    errors = {"temperature_K":temp,"initial_temperature_K":inherited,
              "increment_ledger_J":max(abs(v-history["increment"][k]) for k,v in asdict(increment).items()),
              "cumulative_ledger_J":max(abs(v-history["cumulative"][k]) for k,v in asdict(state.ledger).items())}
    require(all(e<=LIMITS[k] for k,e in errors.items()),f"同线程真实原生重叠超过预算 {errors}")
    return {"step":state.step,"physical_time_s":str(state.time_s),"errors":errors,"limits":LIMITS,
            "original_commit_sha256":source.pins[str(source.work/f"joint_commit{tag}.json")]}


class ReplayCase:
    def __init__(self, parent, steps, checkpoints, resources):
        self.parent,self.steps,self.checkpoints = parent,steps,tuple(checkpoints)
        self.resources = resources

    def __getattr__(self, name):
        return getattr(self.parent,name)


def window(model,work,rows,limit,logs,worker,release,release_sha,coupler,contract,reference):
    from signed_workbench_window import ProcessWindow
    from .production_runtime import SurfaceReadback

    source,state = model.recovery_source
    start,end = (release["window"][name] for name in ("first","last"))

    class Replay(SurfaceReadback,ProcessWindow):
        def accept_post(self,monitor,path,data,pin,row):
            timing = super().accept_post(monitor,path,data,pin,row)
            result = compare_overlap(source,self.pending.state,self.seed,self.pending.energy_increment)
            target = self.work/f"overlap{self.case.tag(self.step)}.json"
            project.write_exclusive(target,result)
            monitor.publish(target,"CHECKED_NATIVE_SAME_THREAD_OVERLAP")
            self.overlap.append(result)
            return timing

        def final_science(self):
            require(self.joint.step==end and len(self.recovery_points)==len(self.case.checkpoints)
                    and [row["step"] for row in self.overlap]==list(range(start,end+1)),
                    "重叠窗口的正式提交或 DPF 检查点不完整")
            return {"comparison":"PRIOR_NATIVE_FORMAL_POST_SAME_THREAD","events":self.overlap,
                    "cumulative_energy_J":asdict(self.joint.ledger),
                    "source_checkpoint_commit":release["resume"]["commit_sha256"]}

    result = Replay(ReplayCase(model,end,release["checkpoint_steps"],release["resources"]),work,rows[:end],limit,logs,worker,
                    release,release_sha,coupler,contract,reference)
    require(state.parent_identity==result.joint.parent_identity and state.step+1==start,
            "实际恢复父状态没有绑定到新窗口的模型合同")
    result.joint,result.step = state,start
    result.records = [record["native_POST"] | {"commit_sha256":source.pins[
        str(source.work/f"joint_commit{model.tag(i)}.json")]} for i,record in enumerate(source.chain[:state.step],1)]
    result.receipts = list(source.series[:state.step])
    result.overlap = []
    return result


def engine(text):
    return native_release.substitute(text,(
        ("track_release import load_model, read_reference, WORKER",
         "track_release import read_reference, WORKER\nfrom ansys_simulation_agent.apdl_workbench_v13.production_recovery import load_model"),
        ("locked_reference(root, release)","locked_reference(Path(release['resume']['candidate']), release)"),
        ("Monitor as TimedMonitor, window as ProcessWindow, locked_reference",
         "Monitor as TimedMonitor, locked_reference\nfrom ansys_simulation_agent.apdl_workbench_v13.production_recovery import window as ProcessWindow"),
        ('operator.joint.step == release["expected_solves"]','operator.joint.step == operator.last'),
        ('report["committed_steps"] = operator.joint.step',
         'report["committed_global_step"] = operator.joint.step\n'
         '                    report["committed_steps"] = operator.joint.step - release["window"]["first"] + 1'),
    ),"正式提交检查点后的原生重叠对照")


def source_files(source, base, start, end):
    pins = dict(base["files"])
    for name in ("OFFLINE_RELEASE.json","batch_entry.py"):
        path = source.candidate/name
        pins[str(path)] = sha_file(path)
    for name in ("JOINT_CONTRACT.json","BATCH_NATIVE_RECEIPT.json","LIFECYCLE.jsonl"):
        path = str(source.evidence/name)
        pins[path] = source.pins[path]
    pins[str(source.evidence/"NATIVE_EVIDENCE_SHA256_INDEX.json")] = source.identity
    for i in range(start,end+1):
        tag = source.model.tag(i)
        for name in (f"joint_commit{tag}.json",f"field{tag}.npz",f"joint{tag}.npz",f"dual{tag}.json"):
            path = str(source.work/name)
            pins[path] = source.pins[path]
    for name in source.chain[start-1]["native_checkpoint"]:
        path = str(source.work/name)
        pins[path] = source.pins[path]
    for path,digest in source.pins.items():
        if Path(path).parent==source.work and Path(path).suffix==".bin":
            pins[path] = digest
    return pins


def replay_decks(model, first, last):
    decks = production_model.compiled_decks(model,first,last)
    used = {line.split(",")[1]+".inp" for lines in decks.values()
            for line in lines if line.startswith("/INPUT,face_group")}
    return {name:lines for name,lines in decks.items() if not name.startswith("face_group") or name in used}


def replay_budget(model, decks, first, last, resources):
    return track_release.resource_plan(ReplayCase(model,last-first+1,model.checkpoints,resources),
                                       decks,model.rows()[first-1:last])


def publish(candidate,evidence,index,checkpoint_step,last):
    from .post import Dataset

    dataset = Dataset(candidate,evidence,index)
    require(type(checkpoint_step) is int and 1<=checkpoint_step<=dataset.count,"请选择已提交的生产检查点")
    tag = dataset.model.tag(checkpoint_step)
    binding = {"candidate":str(dataset.candidate),"evidence":str(dataset.evidence),"index_sha256":dataset.identity,
               "release_sha256":dataset.release_sha,"start_checkpoint":checkpoint_step,"last_step":last,
               "commit_sha256":dataset.pins[str(dataset.work/f"joint_commit{tag}.json")]}
    source,state,_ = source_of(binding)
    base = project.load_json(source.candidate/"OFFLINE_RELEASE.json")
    model = source.model
    first = state.step+1
    marks = sorted({first,last})
    model.checkpoints = tuple(marks)
    resources = base["resources"] | {"wall_seconds":1800,"working_bytes":12*production_model.GIB}
    decks = replay_decks(model,first,last)
    budget = replay_budget(model,decks,first,last,resources)
    fingerprint = project.identity({"source":binding,"policy":sha_file(__file__)})[:12].lower()
    case_id = f"{PREFIX}test_{fingerprint}"
    root = smp.CANDIDATES/case_id
    if root.exists():
        verify(root)
        return root
    stage = smp.CANDIDATES/f".wb13_replay_{uuid4().hex}"
    stage.mkdir()
    try:
        folder = stage/"thermal"
        folder.mkdir()
        (stage/"config").mkdir()
        for filename in ("atomic_ack.py",native.WINDOW,native.WORKER,"NATIVE_MESH.json"):
            (stage/filename).write_bytes((source.candidate/filename).read_bytes())
        (stage/"batch_entry.py").write_text(ENTRY,encoding="ascii")
        (stage/"config/ack_case.toml").write_text(f"[numerical]\nmax_steps = {last}\n",encoding="ascii")
        body = engine((source.candidate/native_release.ENGINE).read_text("utf-8"))
        compile(body,native_release.ENGINE,"exec")
        (stage/native_release.ENGINE).write_text(body,encoding="utf-8",newline="\n")
        for filename,lines in decks.items():
            save_lines(folder/filename,lines)
        project.write_exclusive(folder/"STEP_EQUIVALENCE.json",[r | {"checkpoint":r["step"] in marks} for r in model.rows()])
        live = source_files(source,base,checkpoint_step,last)
        files = live | {str(root/p.relative_to(stage)):sha_file(p) for p in stage.rglob("*") if p.is_file()}
        rel = base | {"case_id":case_id,"scope":case_id.upper()+"_SINGLE_RUN","version":case_id.upper()+"_R1",
                      "process_policy":POLICY,"resume":binding,"expected_solves":last-first+1,
                      "window":{"first":first,"last":last,"global_steps":base["expected_solves"]},
                      "checkpoint_steps":marks,"overlap_limits":LIMITS,"runtime_inputs":live,"files":files,
                      "resources":resources,"resource_estimate":budget,"storage_class":budget["storage_class"]}
        project.write_exclusive(stage/"OFFLINE_RELEASE.json",rel)
        project.write_exclusive(stage/"SINGLE_RUN_REQUEST.json",native_release.request(stage,rel) |
                {"candidate":str(root),"entry":str(root/"batch_entry.py"),"release":str(root/"OFFLINE_RELEASE.json"),
                 "recovery_source":binding,"overlap_limits":LIMITS,"budget":budget})
        stage.rename(root)
    finally:
        if stage.exists():
            require(stage.resolve().parent==smp.CANDIDATES.resolve() and stage.name.startswith(".wb13_replay_"),
                    "恢复发布的暂存根目录不一致")
            shutil.rmtree(stage)
    verify(root)
    return root


def verify(root):
    root = project_path(root)
    release = project.load_json(root/"OFFLINE_RELEASE.json")
    require(root.parent==smp.CANDIDATES and root.name.startswith(PREFIX) and release["case_id"]==root.name
            and release["scope"]==root.name.upper()+"_SINGLE_RUN" and release["version"]==root.name.upper()+"_R1"
            and release["process_policy"]==POLICY and release["overlap_limits"]==LIMITS
            and release["MAPDL_launches"]==release["SOLVE_calls"]==0
            and release["window"]["first"]<=release["window"]["last"]
            and release["window"]["last"]-release["window"]["first"]+1==release["expected_solves"],
            "恢复发布与候选、物理窗口或授权策略不符")
    source,state,_ = source_of(release["resume"])
    first,last,steps = (release["window"][k] for k in ("first","last","global_steps"))
    require(first==state.step+1 and last==release["resume"]["last_step"] and steps==source.model.steps
            and release["checkpoint_steps"]==sorted({first,last}),"恢复步窗口或原生检查点发生变化")
    require({Path(name) for name in release["files"] if Path(name).is_relative_to(root)}
            | {root/"OFFLINE_RELEASE.json",root/"SINGLE_RUN_REQUEST.json"} == {p for p in root.rglob("*") if p.is_file()},
            "恢复候选的实际文件清单发生变化")
    for filename,pin in release["files"].items():
        verified_sha(Path(filename),pin)
    source.model.checkpoints = tuple(release["checkpoint_steps"])
    decks = replay_decks(source.model,first,last)
    require({p.name:p.read_text("ascii").splitlines() for p in (root/"thermal").glob("*.inp")}==decks
            and sum(lines.count("SOLVE") for lines in decks.values())==release["expected_solves"]
            and replay_budget(source.model,decks,first,last,release["resources"])==release["resource_estimate"]
            and project.load_json(root/"SINGLE_RUN_REQUEST.json")["standalone_approval_json"]==native_release.approval(root,release),
            "恢复候选的实际载荷、SOLVE 数量、资源或批准对象不一致")
    return release


def entry(root,options=None):
    return track_release.entry(root,options)
