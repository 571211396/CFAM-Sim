"""Sign a stricter native heat-residual target without changing the physics."""

from hashlib import sha256
from pathlib import Path
import shutil

from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase6 import native_release
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_workbench import project

from . import native_data, release, thermal_dyadic, thermal_residual_study
from .thermal_dyadic import load_model


PREFIX = "wb14_heat_l2_"
ENTRY = thermal_dyadic.ENTRY.replace("apdl_workbench_v14.thermal_dyadic", "apdl_workbench_v14.thermal_convergence")
CONVERGENCE_COMMAND = f"CNVTOL,HEAT,1,{thermal_residual_study.HEAT_NORM_W:.0E},2"


def insert_tolerance(lines):
    anchor = "NROPT,FULL"
    require(lines.count(anchor)==1 and not any(line.startswith("CNVTOL,") for line in lines),
            "热步缺少唯一的完整非线性求解设置")
    at = lines.index(anchor)+1
    return lines[:at]+[CONVERGENCE_COMMAND]+lines[at:]


def changed_inputs(case):
    def deck(lines):
        return ("\n".join(lines)+"\n").encode("ascii")

    prior = {"batch_entry.py":thermal_dyadic.ENTRY.encode("ascii")}
    revised = {"batch_entry.py":ENTRY.encode("ascii")}
    for step in range(1,case.steps+1):
        name = f"setup{case.tag(step)}.inp"
        commands = case.commands(step)[name]
        prior[f"thermal/{name}"] = deck(commands)
        revised[f"thermal/{name}"] = deck(insert_tolerance(commands))
    return prior,revised


def convergence_proof(report, meta):
    results = report["screen"]
    limits = meta["science_limits"]
    require(report["status"]=="OFFLINE_RESIDUAL_QUALIFICATION_COMPLETE" and report["scientific_limits"]==limits
            and results["native_result"] is False and results["steps"]==meta["expected_solves"]
            and report["heat_l2_residual_W"]==thermal_residual_study.HEAT_NORM_W
            and report["study_source_sha256"]==sha_file(thermal_residual_study.__file__)
            and results["max_heat_residual_W"]<=report["heat_l2_residual_W"]
            and results["max_active_temperature_history_difference_K"]<=.5*limits["global_active_temperature_abs_K"]
            and results["max_active_alpha_history_difference"]<=.5*limits["global_active_alpha_abs"]
            and results["max_energy_gate_fraction"]<=1.,
            "全历程离线热残差筛查未通过")
    return {"APDL":CONVERGENCE_COMMAND,"heat_reference_W":1.0,"norm":"L2",
            "absolute_heat_residual_W":report["heat_l2_residual_W"],"offline_screen":results}


def budget(meta, old, new):
    extra = 2*sum(len(new[name])-len(old[name]) for name in new)
    parent = meta["resource_estimate"]
    estimate = parent["conditional_working_estimate_bytes"] + max(0,extra)
    require(estimate<=meta["resources"]["working_bytes"],"收敛设置的输入超出原签名数据上限")
    return parent | {"heat_convergence_additional_inputs_bytes":max(0,extra),
                     "conditional_working_estimate_bytes":estimate}


def request(root,meta):
    return native_release.request(root,meta) | {"convergence_control":meta["convergence_control"],
        "convergence_revision_of":meta["convergence_revision_of"], "resource_estimate":meta["resource_estimate"]}


def publish(candidate,evidence,index_sha,review_path):
    parent,location,index,parent_sha,pins,receipt,work = native_data.authenticated_run(candidate,evidence,index_sha)
    base = thermal_dyadic.verify(parent)
    report_path = project_path(review_path)
    review_sha = sha_file(report_path)
    report = project.load_json(report_path)
    native = report["original_native"]
    original_index = location/"NATIVE_EVIDENCE_SHA256_INDEX.json"
    original_receipt = location/"BATCH_NATIVE_RECEIPT.json"
    require(receipt["status"]=="FAIL_OR_BLOCKED" and receipt["committed_steps"]==3 and receipt["SOLVE_calls"]==4
            and receipt["resource_fault"] is None and receipt["licenses"]["before"]==receipt["licenses"]["after"]
            and native["release_sha256"]==parent_sha and native["evidence"]==str(location)
            and native["index_sha256"]==index and native["receipt_sha256"]==pins[str(original_receipt)],
            "离线热残差复核未绑定实际原生失败回执")
    drain = location/"JOB_EXIT_AFTER_STOP.json"
    verified_sha(drain,pins[str(drain)])
    exited = project.load_json(drain)
    require(exited["job_drained_and_retained_processes_signalled"] and exited["kernel_active_count"]==0
            and exited["all_kernel_member_exit_codes_proven"] and exited["inspection_error"] is None,
            "旧运行的进程排空证据不完整")
    require(all(verified_sha(work/name,item["sha256"])==item["sha256"]
                and pins.get(str(work/name),item["sha256"])==item["sha256"]
                for name,item in report["native_files"].items()),
            "原生温度、初值或日志身份不符")

    control = convergence_proof(report,base)
    revision = {"candidate":str(parent),"release_sha256":parent_sha,"native_index_sha256":index,
                "native_receipt":str(original_receipt),"review":str(report_path),"review_sha256":review_sha}
    case,_ = load_model(parent,base)
    old,new = changed_inputs(case)
    originals = thermal_dyadic.local_hashes(parent,base)
    require(all(sha256(data).hexdigest().upper()==originals[name] for name,data in old.items()),
            "收敛修订的起始 APDL 命令与已签来源不符")
    estimate = budget(base,old,new)
    sources = (Path(__file__).resolve(),Path(thermal_residual_study.__file__).resolve())
    live = base["runtime_inputs"] | {str(p):sha_file(p) for p in sources}
    live.update({str(parent/"OFFLINE_RELEASE.json"):parent_sha, str(original_index):index,
                 str(original_receipt):pins[str(original_receipt)],str(drain):pins[str(drain)],str(report_path):review_sha})
    stamp = project.identity({"revision":revision,"policy":live[str(sources[0])]})[:12].lower()
    root = smp.CANDIDATES/(PREFIX+stamp)
    if not root.exists():
        require(shutil.disk_usage(smp.CANDIDATES).free > estimate["conditional_working_estimate_bytes"],
                "生成收敛修订候选所需空间不足")
        meta = base | release.identity(root.name,release.STATUS,base["process_policy"]) | {
            "convergence_revision_of":revision,"convergence_control":control,"runtime_inputs":live,
            "resource_estimate":estimate,
        }
        with release.staging("thermal_heat_l2") as stage:
            for name in originals:
                target = stage/name
                target.parent.mkdir(parents=True,exist_ok=True)
                if name in new:
                    target.write_bytes(new[name])
                else:
                    shutil.copyfile(parent/name,target)
            release.commit(stage,root,meta,live,request=request)
    verify(root)
    return root


def verify(path):
    root = project_path(path)
    meta = release.verify_inventory(root)
    require(root.name.startswith(PREFIX),"请选择热流残差修订候选")
    revision = meta["convergence_revision_of"]
    parent = project_path(revision["candidate"])
    manifest = parent/"OFFLINE_RELEASE.json"
    verified_sha(manifest,revision["release_sha256"])
    base = project.load_json(manifest)
    report = project_path(revision["review"])
    verified_sha(report,revision["review_sha256"])
    case,_ = load_model(root,meta)
    old,new = changed_inputs(case)
    prior = thermal_dyadic.local_hashes(parent,base)
    exceptions = {"files","case_id","scope","version","runtime_inputs","resource_estimate"}
    require(parent.name.startswith(thermal_dyadic.PREFIX)
            and all(value==meta[key] for key,value in base.items() if key not in exceptions)
            and all(meta["runtime_inputs"].get(name)==pin for name,pin in base["runtime_inputs"].items())
            and all(sha256(value).hexdigest().upper()==prior[key] for key,value in old.items())
            and thermal_dyadic.local_hashes(root,meta)==prior | {k:sha256(v).hexdigest().upper() for k,v in new.items()}
            and meta["resource_estimate"]==budget(base,old,new)
            and meta["convergence_control"]==convergence_proof(project.load_json(report),base)
            and project.load_json(root/"SINGLE_RUN_REQUEST.json")["standalone_approval_json"]==native_release.approval(root,meta),
            "热流残差发布改变了原模型、资源、活动时钟或科学验收门限")
    return meta


def entry(root, options=None):
    return release.entry(root,options,verify_candidate=verify)
