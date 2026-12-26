"""Preserve the signed thermal mesh through MAPDL's coordinate input."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import shutil

import numpy as np

from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase5_followup import coordinate_identity
from ansys_simulation_agent.apdl_platform_phase6 import native_release
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.evidence import read_closed
from ansys_simulation_agent.apdl_workbench import native, project

from . import native_data, release, thermal_publication
from .thermal_publication import load_model


PREFIX = "wb14_nodal_dyadic_"
POLICY = "WB14_THERMAL_BINARY64_NODE_INPUT_WITH_CHECKPOINT_PRE_SOLVE_PROOF_V1"
ENTRY = thermal_publication.ENTRY.replace("apdl_workbench_v14.thermal_publication", "apdl_workbench_v14.thermal_dyadic")
LOG_ERROR = "RST coordinate exceeds binary64 roundtrip identity"


def coordinate_export(tag):
    return [
        "ALLSEL,ALL", "CSYS,0", "*GET,WBNCOUNT,NODE,0,COUNT",
        "*DIM,WBNDAT,ARRAY,WBNCOUNT,4", "WBNODE=0", "*DO,WBNIDX,1,WBNCOUNT",
        "WBNODE=NDNEXT(WBNODE)", "WBNDAT(WBNIDX,1)=WBNODE", "WBNDAT(WBNIDX,2)=NX(WBNODE)",
        "WBNDAT(WBNIDX,3)=NY(WBNODE)", "WBNDAT(WBNIDX,4)=NZ(WBNODE)", "*ENDDO",
        f"*CFOPEN,coords{tag},txt", "*VLEN,WBNCOUNT",
        "*VWRITE,WBNDAT(1,1),WBNDAT(1,2),WBNDAT(1,3),WBNDAT(1,4)", "(4E26.17E3)",
        "*CFCLOS", "*DEL,WBNDAT",
    ]


def insert_presolve(lines, tag):
    marker = f"*CFOPEN,pre{tag},flag"
    require(lines.count(marker) == 1, f"第 {tag} 步缺少唯一 PRE 发布位置")
    at = lines.index(marker)
    return lines[:at] + coordinate_export(tag) + lines[at:]


def verify_pre_coordinates(monitor, mesh, step, tag):
    path = monitor.work / f"coords{tag}.txt"
    raw, fingerprint = read_closed(path, monitor.work)
    table = np.loadtxt(BytesIO(raw), dtype=np.float64, ndmin=2)
    require(table.shape == (len(mesh.node_ids), 4) and np.array_equal(table[:, 0], mesh.node_ids),
            "热学 PRE 原生节点编号或数量与签名网格不同")
    proof = coordinate_identity.coordinate_proof(mesh.node_xyz_m, table[:, 1:])
    pin = monitor.publish(path, "PRE_SOLVE_SIGNED_COORDINATE_EXPORT", fingerprint["sha256"],
                          fingerprint["identity"])
    monitor.lifecycle_event("THERMAL_PRE_SOLVE_COORDINATES_VERIFIED", physical_step=step,
                            sha256=pin["sha256"], **proof)
    return proof


def bind_window(source):
    return native_release.substitute(source, (
        ("class ProcessWindow(BprSupervisor):",
         "from ansys_simulation_agent.apdl_workbench_v14.thermal_dyadic import verify_pre_coordinates\n\n\n"
         "class ProcessWindow(BprSupervisor):"),
        ("        super().accept_pre(monitor,path,data,pin)\n",
         "        super().accept_pre(monitor,path,data,pin)\n"
         "        if self.rows[self.step-1]['checkpoint']:\n"
         "            verify_pre_coordinates(monitor,self.case.definition,self.step,self.case.tag(self.step))\n"),
    ), "热学检查点 PRE 坐标保护")


def changed_inputs(case, window):
    from .structure_dyadic import nodal_input

    def deck(lines):
        return ("\n".join(lines) + "\n").encode("ascii")

    mesh = case.definition
    solid = list(case.solid_deck())
    exact = nodal_input(solid,mesh,{"active":np.ones(len(mesh.connectivity),dtype=bool)})
    original = {"batch_entry.py":thermal_publication.ENTRY.encode("ascii"),
                native.WINDOW:window, "thermal/model.inp":deck(solid)}
    revised = {"batch_entry.py":ENTRY.encode("ascii"), native.WINDOW:bind_window(window.decode("utf-8")).encode("utf-8"),
               "thermal/model.inp":deck(exact)}
    for step in case.checkpoints:
        tag = case.tag(step)
        name = f"pre{tag}.inp"
        pre = case.commands(step)[name]
        original[f"thermal/{name}"] = deck(pre)
        revised[f"thermal/{name}"] = deck(insert_presolve(pre, tag))
    return original, revised


def local_hashes(root, metadata):
    return {Path(name).relative_to(root).as_posix(): digest for name,digest in metadata["files"].items()
            if Path(name).is_relative_to(root)}


def describe(case, before, after, meta):
    # (4E26.17E3) is 104 columns. Allow two more bytes per row for CRLF.
    export_bytes = len(case.definition.node_ids) * len(case.checkpoints) * 106
    deck_delta = sum(len(after[name]) - len(before[name]) for name in after)
    added = export_bytes + 2 * max(0, deck_delta)
    estimate = meta["resource_estimate"]
    total = estimate["conditional_working_estimate_bytes"] + added
    require(total <= meta["resources"]["working_bytes"], "热学坐标证据超出原签名工作数据上限")
    proof = {"input_policy":POLICY, "native_roundtrip_policy":coordinate_identity.POLICY,
             "presolve_coordinate_steps":list(case.checkpoints),
             "node_count":len(case.definition.node_ids), "changed_local_files":sorted(after)}
    return proof, estimate | {"presolve_coordinate_export_bytes":export_bytes,
                              "presolve_total_additional_budget_bytes":added,
                              "conditional_working_estimate_bytes":total}


def request(root, meta):
    return native_release.request(root,meta) | {
        "coordinate_revision_of":meta["coordinate_revision_of"], "coordinate_input":meta["coordinate_input"],
        "resource_estimate":meta["resource_estimate"],
    }


def publish(candidate, evidence, index_sha256):
    from . import structure_dyadic

    parent, location, index, parent_sha, pins, receipt, work = native_data.authenticated_run(
        candidate, evidence, index_sha256)
    base = thermal_publication.verify(parent)
    failure = receipt["failures"].get("run",{}).get("detail","")
    require(receipt["status"] == "FAIL_OR_BLOCKED" and receipt["SOLVE_calls"] == 1
            and receipt["committed_steps"] == 0 and receipt["resource_fault"] is None
            and receipt["progress"]["native_exported_step_numbers"] == [1] and "DPF worker exited before READ" in failure,
            "坐标修订需要 DPF 阻断且未提交的首步运行")
    drain = location / "JOB_EXIT_AFTER_STOP.json"
    verified_sha(drain,pins[str(drain)])
    exit_info = project.load_json(drain)
    require(exit_info["job_drained_and_retained_processes_signalled"] and exit_info["kernel_active_count"] == 0
            and exit_info["all_kernel_member_exit_codes_proven"] and exit_info["inspection_error"] is None
            and receipt["licenses"]["before"] == receipt["licenses"]["after"],
            "原运行的 Job 排空、资源监控或许可证归还证据不完整")
    log = work / "dpf_resident.raw"
    verified_sha(log,pins[str(log)])
    require(LOG_ERROR in log.read_text("utf-8"), "原生阻断并非已确认的网格坐标往返问题")
    original_index = location / "NATIVE_EVIDENCE_SHA256_INDEX.json"
    original_receipt = location / "BATCH_NATIVE_RECEIPT.json"
    revision = {"candidate":str(parent), "release_sha256":parent_sha, "native_index_sha256":index,
                "native_receipt":str(original_receipt), "raw_worker_sha256":pins[str(log)]}

    case,_ = load_model(parent,base)
    before,after = changed_inputs(case,(parent/native.WINDOW).read_bytes())
    originals = local_hashes(parent,base)
    require(all(sha256(data).hexdigest().upper() == originals[name] for name,data in before.items()),
            "原热学坐标命令与签名文件不一致")
    proof, estimate = describe(case,before,after,base)
    dependencies = (Path(__file__).resolve(), Path(structure_dyadic.__file__).resolve())
    runtime = base["runtime_inputs"] | {str(path):sha_file(path) for path in dependencies}
    runtime.update({str(parent/"OFFLINE_RELEASE.json"):parent_sha, str(parent/native.WINDOW):originals[native.WINDOW],
                    str(original_index):index, str(original_receipt):pins[str(original_receipt)], str(drain):pins[str(drain)]})
    stamp = project.identity({"revision":revision,"policy":runtime[str(dependencies[0])]})[:12].lower()
    root = smp.CANDIDATES / (PREFIX+stamp)
    if not root.exists():
        require(shutil.disk_usage(smp.CANDIDATES).free > estimate["conditional_working_estimate_bytes"],
                "生成坐标修订候选所需空间不足")
        meta = {k:v for k,v in base.items() if k != "coordinate_text_roundtrip"}
        meta |= release.identity(root.name,release.STATUS,thermal_publication.POLICY) | {
            "coordinate_revision_of":revision, "coordinate_input":proof, "runtime_inputs":runtime,
            "resource_estimate":estimate,
        }
        with release.staging("thermal_dyadic") as stage:
            for name in originals:
                target = stage / name
                target.parent.mkdir(parents=True,exist_ok=True)
                if name in after:
                    target.write_bytes(after[name])
                else:
                    shutil.copyfile(parent/name,target)
            release.commit(stage,root,meta,runtime,request=request)
    verify(root)
    return root


def verify(path):
    root = project_path(path)
    meta = release.verify_inventory(root)
    require(root.name.startswith(PREFIX), "请选择热学坐标修订候选")
    revision = meta["coordinate_revision_of"]
    parent = project_path(revision["candidate"])
    manifest = parent / "OFFLINE_RELEASE.json"
    verified_sha(manifest,revision["release_sha256"])
    base = project.load_json(manifest)
    case,_ = load_model(root,meta)
    before,after = changed_inputs(case,(parent/native.WINDOW).read_bytes())
    originals = local_hashes(parent,base)
    revised = local_hashes(root,meta)
    proof, estimate = describe(case,before,after,base)
    exceptions = {"files","case_id","scope","version","runtime_inputs","resource_estimate","coordinate_text_roundtrip"}
    require(parent.name.startswith(thermal_publication.PREFIX)
            and all(meta[key] == value for key,value in base.items() if key not in exceptions)
            and all(meta["runtime_inputs"].get(name) == pin for name,pin in base["runtime_inputs"].items())
            and all(sha256(data).hexdigest().upper() == originals[name] for name,data in before.items())
            and revised == originals | {k:sha256(v).hexdigest().upper() for k,v in after.items()}
            and meta["coordinate_input"] == proof and meta["resource_estimate"] == estimate
            and project.load_json(root/"SINGLE_RUN_REQUEST.json")["standalone_approval_json"] == native_release.approval(root,meta),
            "坐标修订改变了原签名物理输入、验收门限或资源约束")
    return meta


def entry(root, options=None):
    return release.entry(root,options,verify_candidate=verify)
