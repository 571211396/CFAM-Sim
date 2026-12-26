"""Resume the proven thermochemical state without reusing the old launch."""

from pathlib import Path
import shutil

from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase6 import native_release
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.surface import save_lines
from ansys_simulation_agent.apdl_workbench import native, project
from ansys_simulation_agent.apdl_workbench_v11 import recovery
from ansys_simulation_agent.apdl_workbench_v13 import production_recovery

from . import (
    continuation, joint_store, native_data, release, structure_dyadic, thermal_convergence,
    thermal_dyadic, thermal_interruption,
)
from .continuation import window


PREFIX = "wb14_resume_durable_"
POLICY = "V14_SIGNED_DURABLE_JOINT_CHECKPOINT_CONTINUATION_V1"
ENTRY = continuation.ENTRY.replace("apdl_workbench_v14.continuation", "apdl_workbench_v14.thermal_interruption_resume")


def restore(review_path,review_sha):
    path = project_path(review_path)
    verified_sha(path,review_sha)
    facts = project.load_json(path)
    require(facts["status"]==thermal_interruption.POLICY and facts["qualification_pending"] is None
            and facts["post_interruption_checkpoint_reread"]["temperature_bitwise"] is True
            and facts["source_native_receipt"] is None and facts["source_job_closeout"]=="NOT_PROVEN",
            "源文件必须是通过独立读回的实际中断检查点复核")
    root,where,meta,stamp,claim,work = thermal_interruption.original(facts["source_candidate"],facts["source_evidence"])
    count,first = facts["persisted_POST_steps"],facts["checkpoint_step"]+1
    require(facts["source_release_sha256"]==stamp and facts["source_claim"]==claim and facts["source_work"]==str(work)
            and facts["observed_license"]["in_use"]==0 and first-1==max(n for n in meta["checkpoint_steps"] if n<=count)
            and facts["last_exported_uncommitted_step"]==count+1==facts["native_SOLVE_converged"]
            and [row["step"] for row in facts["independent_offline_overlap"]]==list(range(first,count+1)),
            "原生中断证据与最末检查点或复核窗口不符")
    source = thermal_interruption.Source(root,where,stamp,work,facts["files"],count,meta=meta)
    state,coupler = recovery.restore(source,first-1)
    source.review_path,source.review_sha = path,review_sha
    return source,state,coupler


def source_binding(source, point):
    result = continuation.binding(source,point,source.model.steps,None)
    result.update(index_sha256=None,source_review=str(source.review_path),source_review_sha256=source.review_sha,
                  historical_exit_codes="NOT_PROVEN",source_acceptance=thermal_interruption.POLICY)
    return result


def bound_source(meta):
    parent = meta["resume"]
    source,state,coupler = restore(parent["source_review"],parent["source_review_sha256"])
    require(source_binding(source,state.step)==parent,"续算的独立复核源或检查点身份不符")
    return source,state,coupler


def load_model(root, meta):
    source,state,coupler = bound_source(meta)
    source.model.recovery_inputs = source,state
    return source.model,coupler


def compile_decks(source, first, last):
    model = source.model
    decks,rows,marks = continuation.decks_and_rows(model,first,last)
    decks["model.inp"] = structure_dyadic.nodal_input(
        decks["model.inp"],model.definition,{"active":[True]*len(model.conn)})
    for step in range(first,last+1):
        tag = model.tag(step)
        key = f"setup{tag}.inp"
        decks[key] = thermal_convergence.insert_tolerance(decks[key])
        if step in marks:
            key = f"pre{tag}.inp"
            decks[key] = thermal_dyadic.insert_presolve(decks[key],tag)
    return decks,rows,marks


def adapt_engine(body):
    return native_release.substitute(body,(
        ("from ansys_simulation_agent.apdl_workbench_v14.thermal_publication import load_model, WORKER",
         "from ansys_simulation_agent.apdl_workbench_v14.release import WORKER\n"
         "from ansys_simulation_agent.apdl_workbench_v14.thermal_interruption_resume import load_model"),
        ("from ansys_simulation_agent.apdl_workbench_v14.surf152_reference import window as ProcessWindow",
         "from ansys_simulation_agent.apdl_workbench_v14.thermal_interruption_resume import window as ProcessWindow"),
        ("locked_reference(root, release)","locked_reference(Path(release['resume']['candidate']), release)"),
        ('operator.joint.step == release["expected_solves"]','operator.joint.step == operator.last'),
        ('report["committed_steps"] = operator.joint.step',
         'report["committed_global_step"] = operator.joint.step\n'
         '                    report["committed_steps"] = operator.joint.step - release["window"]["first"] + 1'),
    ),"中断后的联合恢复及有界绝对物理钟")


def archive_files(source,step,root):
    tag = source.model.tag(step)
    marks = dict(rth=f"check{tag}.rth",db=f"check{tag}.db",apdl_temp=f"t{tag}.txt")
    independent = source.series[step-1]["checkpoint"]["readback"]
    archive = {key:{"path":str(root/"anchor"/name),"sha256":source.pins[str(source.work/name)]}
               for key,name in marks.items()}
    return archive | {"nodes":independent["nnod"],"elements":independent["nelm"],
                      "native_time_s":independent["native_time_s"]},marks


def resource_estimate(source, decks, first, last, marks, anchor_size):
    model = source.model
    window_model = production_recovery.ReplayCase(model,last-first+1,marks,model.resources)
    budget = production_recovery.replay_budget(window_model,decks,first,last,model.resources)
    chemistry = joint_store.state_budget(model,first,last,marks)
    coords = len(model.definition.node_ids)*106*len(marks)
    total = budget["conditional_working_estimate_bytes"]+2*anchor_size+chemistry+coords
    require(total<=model.resources["working_bytes"],"原生续算预测文件、真实锚点及化学状态超出预算")
    return budget | {"conditional_working_estimate_bytes":total,"original_checkpoint_bytes":anchor_size,
                     "joint_state_bytes":chemistry,"presolve_coordinate_export_bytes":coords}


def request(root, meta):
    return native_release.request(root,meta) | {"source_recovery_policy":thermal_interruption.POLICY,
        "resume":meta["resume"],"overlap_limits":meta["overlap_limits"],"resource_estimate":meta["resource_estimate"],
        "source_engineering_exit_codes":"NOT_PROVEN"}


def publish(review):
    path = project_path(review)
    source,state,_ = restore(path,sha_file(path))
    parent = source_binding(source,state.step)
    first,last = state.step+1,source.model.steps
    name = PREFIX+project.identity({"parent":parent,"implementation":sha_file(__file__)})[:12].lower()
    root = smp.CANDIDATES/name
    if not root.exists():
        from contextlib import closing
        from windows_path_guard import RootLease
        from ansys_simulation_agent.apdl_bpr_r2.reader import protected_input

        decks,rows,marks = compile_decks(source,first,last)
        archive,names = archive_files(source,state.step,root)
        anchor_size = sum((source.work/name).stat().st_size for name in names.values())
        budget = resource_estimate(source,decks,first,last,marks,anchor_size)
        require(shutil.disk_usage(smp.CANDIDATES).free > budget["conditional_working_estimate_bytes"],
                "工作区卷原生续算发布余量不足")
        original = source.release
        live = original["runtime_inputs"] | source.pins
        for asset in ("REFERENCE_T.npy","REFERENCE_ALPHA.npy","REFERENCE_NO_FEEDBACK_T.npy","NATIVE_MESH.json"):
            candidate_file = str(source.candidate/asset)
            live[candidate_file] = original["files"][candidate_file]
        for dependency in (Path(__file__).resolve(),Path(thermal_interruption.__file__).resolve(),
                           Path(continuation.__file__).resolve(),Path(production_recovery.__file__).resolve(),
                           Path(native_data.__file__).resolve()):
            live[str(dependency)] = sha_file(dependency)
        live[str(path)] = source.review_sha
        meta = original | release.identity(name,POLICY,POLICY) | {"resume":parent,
            "window":{"first":first,"last":last,"global_steps":last},"expected_solves":last-first+1,
            "checkpoint_steps":list(marks),"native_preflight_reference":archive,
            "overlap_limits":continuation.LIMITS,"resource_estimate":budget,
            "storage_class":budget["storage_class"],"runtime_inputs":live}
        with release.staging("thermal_resume_interrupt") as stage:
            for folder in ("thermal","config","anchor"):
                (stage/folder).mkdir()
            for filename in ("atomic_ack.py",native.WINDOW,native.WORKER,"NATIVE_MESH.json"):
                shutil.copyfile(source.candidate/filename,stage/filename)
            with closing(RootLease(source.work)) as lease:
                for role,filename in names.items():
                    original_path = source.work/filename
                    with protected_input(lease,original_path,512<<20):
                        shutil.copyfile(original_path,stage/"anchor"/filename)
                        verified_sha(stage/"anchor"/filename,archive[role]["sha256"])
            adapted = adapt_engine((source.candidate/native_release.ENGINE).read_text("utf-8"))
            compile(adapted,native_release.ENGINE,"exec")
            (stage/native_release.ENGINE).write_text(adapted,encoding="utf-8",newline="\n")
            (stage/"batch_entry.py").write_text(ENTRY,encoding="ascii")
            (stage/"config/ack_case.toml").write_text(f"[numerical]\nmax_steps = {last}\n",encoding="ascii")
            for filename,lines in decks.items():
                save_lines(stage/"thermal"/filename,lines)
            project.write_exclusive(stage/"thermal/STEP_EQUIVALENCE.json",rows)
            release.commit(stage,root,meta,live,request=request)
    verify(root)
    return root


def verify(path):
    root = project_path(path)
    meta = release.verify_inventory(root)
    source,state,_ = bound_source(meta)
    first,last = state.step+1,source.model.steps
    decks,rows,marks = compile_decks(source,first,last)
    archive,names = archive_files(source,state.step,root)
    anchor_size = sum((root/"anchor"/name).stat().st_size for name in names.values())
    identical = ("model","backend","resources","science_limits","code","closeout_policy","reference_files","convergence_control")
    require(root.name.startswith(PREFIX) and meta["status"]==meta["process_policy"]==POLICY
            and all(meta[key]==source.release[key] for key in identical)
            and meta["expected_solves"]==last-first+1 and meta["overlap_limits"]==continuation.LIMITS
            and meta["window"]=={"first":first,"last":last,"global_steps":last} and meta["checkpoint_steps"]==list(marks)
            and meta["native_preflight_reference"]==archive
            and meta["resource_estimate"]==resource_estimate(source,decks,first,last,marks,anchor_size)
            and (root/"thermal/STEP_EQUIVALENCE.json").read_bytes()==project.encoded(rows)
            and {p.name:p.read_text("ascii").splitlines() for p in (root/"thermal").glob("*.inp")}==decks
            and project.load_json(root/"SINGLE_RUN_REQUEST.json")["standalone_approval_json"]==native_release.approval(root,meta),
            "联合恢复改变了原热载荷、求解精度、科学门限或已签窗口")
    return meta


def entry(root, options=None):
    return release.entry(root,options,verify_candidate=verify)


class Dataset(native_data.Dataset):
    def __init__(self,candidate,evidence,digest):
        self.release = verify(candidate)
        (self.candidate,self.evidence,self.identity,self.release_sha,self.pins,self.receipt,self.work) = (
            native_data.authenticated_run(candidate,evidence,digest))
        self.original,state,_ = bound_source(self.release)
        self.key,self.model = self.release["case_id"],self.original.model
        self.model_input_sha256 = self.release["model"]["payload_sha256"]
        self.count = self.receipt["committed_global_step"]
        require(state.step<self.count<=self.model.steps,"恢复运行没有已提交后续状态")
        self.points = self.original.points[:state.step]
        self._append(state.step+1,self.count,self.work,self.pins,self.release_sha,
                     self.release["resume"]["checkpoint_commit_sha256"],self.release["checkpoint_steps"])
        self._metadata()
        self.metadata["recovery_parent"] = self.release["resume"]

    def structure_pins(self):
        return super().structure_pins() | {str(self.original.review_path):self.original.review_sha}
