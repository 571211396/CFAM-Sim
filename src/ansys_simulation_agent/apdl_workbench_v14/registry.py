"""Associate projects, signed releases, original approvals and real run evidence."""

from datetime import datetime
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_platform.paths import PROJECT, project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_workbench import project
from ansys_simulation_agent.apdl_workbench_v13 import result_cleanup

from . import (
    continuation, native_data, radiation_revision, release, structure, structure_capacity, structure_dyadic,
    structure_guarded, structure_production,
    structure_live, thermal_convergence, thermal_dyadic, thermal_interruption_resume, thermal_publication,
)


from ..portable import WORK
ROOT = WORK/"workbench/v14/runtime"
CHANNELS = {release.PREFIX:release,continuation.PREFIX:continuation,
            structure_production.PREFIX:structure_production,
            structure_guarded.PREFIX:structure_guarded,
            structure_capacity.PREFIX:structure_capacity,
            structure_dyadic.PREFIX:structure_dyadic,structure_live.PREFIX:structure_live,structure.PREFIX:structure,
            radiation_revision.PREFIX:radiation_revision,thermal_publication.PREFIX:thermal_publication,
            thermal_dyadic.PREFIX:thermal_dyadic,thermal_convergence.PREFIX:thermal_convergence,
            thermal_interruption_resume.PREFIX:thermal_interruption_resume}
STRUCTURAL_CHANNELS = (structure, structure_live, structure_dyadic, structure_capacity, structure_guarded, structure_production)
NODAL_THERMAL_CHANNELS = (radiation_revision, thermal_publication, thermal_dyadic, thermal_convergence)


def channel(candidate):
    name = Path(candidate).name
    return next((module for prefix,module in CHANNELS.items() if name.startswith(prefix)),None)


def claim_path(candidate):
    root = project_path(candidate)
    meta = project.load_json(root/"OFFLINE_RELEASE.json")
    digest = sha_file(root/"OFFLINE_RELEASE.json")
    identity = sha256(f"{meta['scope']}:{digest}".encode("ascii")).hexdigest().upper()
    return smp.CLAIMS/f"{identity}.json", meta, digest


def registered_claim(candidate):
    path,meta,digest = claim_path(candidate)
    if not path.is_file():
        return None
    binding = project.load_json(path)
    require(binding["scope"]==meta["scope"] and binding["version"]==meta["version"]
            and binding["release_sha256"]==digest and binding["entry_sha256"]==sha_file(Path(candidate)/"batch_entry.py"),
            "单次运行登记与候选身份不一致")
    return binding


def associate(path,root):
    path = project_path(path).resolve(strict=True)
    root = project_path(root)
    identity = sha_file(root/"OFFLINE_RELEASE.json")
    doc = project.read_project(path)
    prefix = sha256(str(path).casefold().encode("utf-8")).hexdigest()[:32]
    action = {"project":str(path),"project_sha256":project.identity(doc),"candidate":str(root),
              "release_sha256":identity,"approval_request":str(root/"SINGLE_RUN_REQUEST.json")}
    target = ROOT/"projects"/prefix/(identity+".json")
    if target.exists():
        require(project.load_json(target)==action,"项目发布索引身份不同")
    else:
        project.write_exclusive(target,action)
    return action


def latest(path):
    path = project_path(path).resolve(strict=True)
    document = project.identity(project.read_project(path))
    prefix = sha256(str(path).casefold().encode("utf-8")).hexdigest()[:32]
    entries = sorted((ROOT/"projects"/prefix).glob("*.json"),key=lambda p:p.stat().st_mtime_ns,reverse=True)
    for path_index in entries:
        body = project.load_json(path_index)
        if body["project"]!=str(path) or body["project_sha256"]!=document:
            continue
        candidate = project_path(body["candidate"])
        if not candidate.is_dir() or (candidate/"TEST_CANDIDATE_RETIRED.json").exists():
            continue
        verified_sha(candidate/"OFFLINE_RELEASE.json",body["release_sha256"])
        return candidate
    return None


def approve_record(candidate, record):
    root,record = map(project_path,(candidate,record))
    module = channel(root)
    require(module is not None,"此功能适用于 V1.4 候选")
    meta = module.verify(root)
    smp.configure(root)
    from structural_approval import verify_message

    pin = sha_file(record)
    raw = project.load_json(record)
    if "human_approval_record" in raw:
        grant = smp.approved_grant(root,meta,record,pin)
        return record,pin,grant
    expected = project.load_json(root/"SINGLE_RUN_REQUEST.json")["standalone_approval_json"]
    verify_message(raw,expected)
    verified_sha(record,pin)
    closeout = meta["closeout_policy"]
    grant = {**expected,"resources":meta["resources"],"backend":meta["backend"],
        "expected_solves":meta["expected_solves"],"execution_purpose":"SIGNED_V14_WORKBENCH_NATIVE_VALIDATION",
        "engineering_policy_approval":smp.POLICY,"maximum_starts":1,"SOLVE_authorized":True,
        "authorization_id":"wb14_author_"+expected["release_sha256"][:16]+"_"+pin[:16],
        "human_approval_record":str(record),"human_approval_record_sha256":pin,
        "production_closeout_policy":closeout["name"] if isinstance(closeout,dict) else closeout}
    if module in STRUCTURAL_CHANNELS:
        grant.update(source_acceptance_policy=structure.POLICY,coordinate_policy_approval=meta["coordinate_policy"])
    else:
        grant["process_policy_approval"] = meta["process_policy"]
    target = ROOT/"authorizations"/(grant["authorization_id"]+".json")
    if target.exists():
        require(project.load_json(target)==grant,"批准对象的自动关联不一致")
    else:
        project.write_exclusive(target,grant)
    digest = sha_file(target)
    return target,digest,smp.approved_grant(root,meta,target,digest)


def run(candidate, record, *, process_started=None):
    root = project_path(candidate)
    require(registered_claim(root) is None,"该授权的唯一原生启动已被占用")
    grant,pin,_ = approve_record(root,record)
    evidence = smp.RUNS/(root.name+"_"+datetime.now().strftime("%Y%m%d_%H%M%S")+"_"+uuid4().hex[:6])
    mode = "--native-structure" if channel(root) in STRUCTURAL_CHANNELS else "--native-coupled"
    argv = [sys.executable,"-I","-B","-X","utf8",str(root/"batch_entry.py"),mode,
            "--approval-file",str(grant),"--approval-sha256",pin,"--evidence-root",str(evidence)]
    # Leave launch, run/kill ownership and the one-time claim to the signed controller.
    with subprocess.Popen(argv,cwd=PROJECT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding="utf-8",
                         creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)) as process:
        if process_started is not None:
            process_started(process)
        output,error = process.communicate()
        code = process.returncode
    report = {"controller_exit_code":code,"controller_stderr":error,
              "controller_stdout":output,"candidate":str(root),"evidence":str(evidence)}
    index = evidence/result_cleanup.INDEX
    if index.is_file() and registered_claim(root):
        digest = sha_file(index)
        target = ROOT/"runs"/(sha_file(root/"OFFLINE_RELEASE.json")+".json")
        binding = {"candidate":str(root),"evidence":str(evidence),"index_sha256":digest}
        raw = project.load_json(evidence/"BATCH_NATIVE_RECEIPT.json")
        verified_sha(evidence/"BATCH_NATIVE_RECEIPT.json",project.load_json(index)["files"][str(evidence/"BATCH_NATIVE_RECEIPT.json")])
        require(raw["claim"]["binding"]["evidence_root"]==str(evidence),"正式回执没有绑定此运行记录")
        project.write_exclusive(target,binding)
        report |= binding
    return report


def origin(candidate, *, evidence=None, digest=None):
    root = project_path(candidate)
    binding = registered_claim(root)
    require(binding is not None,"候选尚无已占用原生启动记录")
    location = project_path(binding["evidence_root"])
    require(location.parent==smp.RUNS and (evidence is None or project_path(evidence)==location),
            "证据目录不属于此候选")
    if digest is None:
        pin = ROOT/"runs"/(binding["release_sha256"]+".json")
        require(pin.is_file(),"该运行经外部入口执行。首次导入需要对应正式证据索引 SHA")
        recorded = project.load_json(pin)
        digest = recorded["index_sha256"]
        require(recorded=={"candidate":str(root),"evidence":str(location),"index_sha256":digest},
                "自动结果索引与原生登记不符")
    return root,location,verified_sha(location/result_cleanup.INDEX,digest.upper())


def open_result(candidate, *, evidence=None, digest=None):
    module = channel(candidate)
    require(not (project_path(candidate)/"TEST_CANDIDATE_RETIRED.json").exists(),
            "该测试候选已退役。代表性原生结果包及验证记录见 V1.4 交付说明。")
    if module in NODAL_THERMAL_CHANNELS:
        return native_data.Dataset(*origin(candidate,evidence=evidence,digest=digest),adapter=module)
    if module in (structure_capacity, structure_guarded, structure_production):
        return module.Dataset(*origin(candidate,evidence=evidence,digest=digest))
    cls = structure.Dataset if module in STRUCTURAL_CHANNELS else {
        release:native_data.Dataset,continuation:native_data.ContinuedDataset,
        thermal_interruption_resume:thermal_interruption_resume.Dataset}.get(module)
    require(cls is not None,"请选择新版基板热、续算或结构候选")
    return cls(*origin(candidate,evidence=evidence,digest=digest))


def status(candidate):
    root = project_path(candidate)
    _,meta,identity = claim_path(root)
    binding = registered_claim(root)
    info = {"candidate":str(root),"scope":meta["scope"],"release_sha256":identity,
            "expected_solves":meta["expected_solves"],"start_occupied":bool(binding),
            "engineering":"WAITING_FOR_FORMAL_START","scientific_status":"PENDING","committed_steps":0}
    retirement = root/"TEST_CANDIDATE_RETIRED.json"
    if retirement.is_file():
        info.update(result_availability="TEST_RETIRED",retirement=str(retirement))
        if not binding:
            info["engineering"] = "TEST_CANDIDATE_RETIRED"
    if binding:
        where = project_path(binding["evidence_root"])
        info["evidence"] = str(where)
        receipt,index = where/"BATCH_NATIVE_RECEIPT.json",where/result_cleanup.INDEX
        if receipt.is_file() and index.is_file():
            verified_sha(receipt,project.load_json(index)["files"][str(receipt)])
            fields = project.load_json(receipt)
            require(fields["claim"]["binding"]==binding,"状态回执来自另一原生任务")
            info.update({key:fields[key] for key in ("SOLVE_calls","committed_steps","native_completion",
                "scientific_status","science","safe_drain","resource_fault","failures","recovery_points") if key in fields})
            info["engineering"] = fields["status"]
            if "stages_POST_committed" in fields:
                info["committed_steps"] = len(fields["stages_POST_committed"])
        else:
            info["engineering"] = "START_CLAIM_PRESENT_AWAITING_FINAL_RECEIPT"
    return info


def clean_test(candidate, *, keep, apply=False):
    root,evidence,digest = origin(candidate)
    require(channel(root) in (release,continuation,*NODAL_THERMAL_CHANNELS),"当前精简清理处理热学 TEST 运行")
    meta = channel(root).verify(root)
    require(meta["retention"]["profile"]=="TEST","该运行采用正式科研保留策略")
    _,_,_,_,pins,receipt,work = native_data.authenticated_run(root,evidence,digest)
    require(result_cleanup.detached(receipt),"存在不完整的科学结果或工程关闭证据")
    work = result_cleanup.directory(work,storage.storage_paths().mapdl_run_root)
    keep = set(keep)
    require(keep<=set(meta["checkpoint_steps"]),"保留步号必须对应此运行现有原生检查点")
    paths = sorted(p for p in map(Path,pins) if p.parent==work and
        (result_cleanup.PAYLOAD.fullmatch(p.name) or result_cleanup.PRODUCTION_PAYLOAD.fullmatch(p.name)) and
        not any(p.name in {f"check{step:03}.db",f"check{step:03}.rth",f"field{step:03}.npz",f"joint{step:03}.npz"}
                for step in keep))
    sizes = {path:result_cleanup.regular(path).st_size for path in paths}
    summary = {"status":"DRY_RUN","scope":meta["scope"],"files_selected":len(paths),
               "bytes_selected":sum(sizes.values()),"original_index_sha256":digest,"retained_checkpoint_steps":sorted(keep)}
    if apply:
        smp.configure(root)
        with smp.launch_lock():
            result_cleanup.idle()
            protected = set(map(str,paths))
            marker = evidence/result_cleanup.RECORD
            require(not marker.exists(),"该测试运行已退役")
            for prefix in (continuation.PREFIX,structure.PREFIX):
                for existing in smp.CANDIDATES.glob(prefix+"*/OFFLINE_RELEASE.json"):
                    require(protected.isdisjoint(project.load_json(existing)["files"]),
                            f"该测试数据仍被候选 {existing.parent.name} 使用")
            for path in paths:
                verified_sha(path,pins[str(path)])
            pending = evidence/"TEST_RESULTS_RETIREMENT_PENDING.json"
            project.write_exclusive(pending,summary|{"status":"RETIREMENT_IN_PROGRESS"})
            outcome = result_cleanup.delete_exact(paths)
            summary.update(outcome,status="PARTIAL_TEST_RETIREMENT" if outcome["unremoved"] else "RETIRED_TEST_RESULTS")
            project.write_exclusive(marker,summary)
            pending.unlink()
    return summary
