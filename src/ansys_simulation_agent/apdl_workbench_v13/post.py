"""Bind the existing frame cache and APDL postprocessor to a substrate run."""

from contextlib import contextmanager
from dataclasses import asdict
from fractions import Fraction
import json
from pathlib import Path

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_workbench import project
from ansys_simulation_agent.apdl_workbench_v11 import result_access
from ansys_simulation_agent.apdl_workbench_v12 import apdl_post
from ansys_simulation_agent.apdl_workbench_v12 import apdl_post_macros
from ansys_simulation_agent.apdl_workbench_v12.apdl_post_sources import Sequence

from . import demos, result_cleanup, track_release as release


class Dataset(result_access.NativeThermal):
    def __init__(self,candidate,evidence,digest):
        self.candidate, self.evidence = project_path(candidate), project_path(evidence)
        require(self.evidence.parent==smp.RUNS,"请选择正式原生证据目录")
        require(not any((self.evidence/name).is_file() for name in
                        (result_cleanup.RECORD,"TEST_RESULTS_RETIREMENT_PENDING.json")),
                "该测试结果已退役或正在清理。原签名、回执和索引仍可查阅")
        index = self.evidence/"NATIVE_EVIDENCE_SHA256_INDEX.json"
        self.identity = verified_sha(index,digest.upper())
        self.pins = project.load_json(index)["files"]
        rel = release.verify(self.candidate)
        self.release_sha = sha_file(self.candidate/"OFFLINE_RELEASE.json")
        self.model_input_sha256 = rel["model"]["payload_sha256"]
        self.model,_ = release.load_model(self.candidate,rel)
        self.key = rel["case_id"]
        receipt_file = self.evidence/"BATCH_NATIVE_RECEIPT.json"
        receipt = json.loads(self.read(receipt_file))
        self.work = Path(receipt["work"]).resolve(strict=True)
        self.count = receipt["committed_steps"]
        require(self.work.parent==storage.storage_paths().mapdl_run_root.resolve()
                and type(self.count) is int and 1<=self.count<=self.model.steps and receipt["data_integrity"],
                "缺少完整的正式提交、文件保护或工作目录证据")
        claim = receipt["claim"]
        claim_file = project_path(claim["path"])
        require(claim_file.parent==smp.CLAIMS,"原生结果缺少单次启动登记")
        verified_sha(claim_file,claim["sha256"])
        bind = project.load_json(claim_file)
        require(bind==claim["binding"] and bind["scope"]==rel["scope"] and bind["release_sha256"]==self.release_sha
                and bind["entry_sha256"]==sha_file(self.candidate/"batch_entry.py") and bind["work"]==str(self.work)
                and bind["evidence_root"]==str(self.evidence),"结果身份与候选不一致")
        self.chain,self.series = [],[]
        parent = None
        for step in range(1,self.count+1):
            tag = self.model.tag(step)
            name = self.work/f"joint_commit{tag}.json"
            record = json.loads(self.read(name))
            require(record["status"]=="POST_ACK_COMMITTED" and record["physical_step"]==step
                    and record["parent_commit_sha256"]==parent and record["creator_release_sha256"]==self.release_sha
                    and Fraction(record["physical_time_s"])==self.model.interval(step).right_s
                    and self.read(self.work/f"gpost{tag}.ok").strip()==b"BALLOW=1","结果未正式提交，或物理时钟和谱系不一致")
            files = record["native_checkpoint"]
            expected = {f"check{tag}.db",f"check{tag}.rth"} if step in self.model.checkpoints else set()
            require(set(files)==expected and all(self.pins[str(self.work/filename)]==pin["sha256"] for filename,pin in files.items()),
                    "DB/RTH 检查点的文件身份不一致")
            self.chain.append(record)
            self.series.append(json.loads(self.read(self.work/f"dual{tag}.json")))
            parent = self.pins[str(name)]
        self.metadata = {"frames":self.count,"expected_frames":self.model.steps,"native_solves":receipt["SOLVE_calls"],
                         "native_completion":receipt["native_completion"],"science":receipt["scientific_status"],
                         "engineering":receipt["status"],"release_sha256":self.release_sha,
                         "evidence_index_sha256":self.identity,"source_receipt":str(receipt_file),
                         "structure_input_ready":bool(release.is_revised(self.candidate)
                             and self.model.doc.get("sequence",{}).get("structural_mode") in project.STRUCTURE_MODES
                             and self.count==self.model.steps==receipt["SOLVE_calls"]
                             and receipt["native_completion"]=="WINDOW_COMPLETE"
                             and receipt["scientific_status"]=="FULL_PROCESS_JOINT_SCIENCE_VERIFIED"
                             and receipt.get("safe_drain") and receipt.get("monitor_closed")
                             and not receipt.get("resource_fault") and not receipt.get("failures"))}


def open_run(candidate,evidence,index):
    return result_access.Frames(Dataset(candidate,evidence,index))


@contextmanager
def sequence(*,archive=None,candidate=None,evidence=None,index=None):
    if archive in demos.SAMPLES:
        require(not candidate and not evidence and not index, "演示数据不需要候选或回执目录")
        yield demos.SampleSequence(archive)
    elif candidate and release.follows(candidate):
        require(not archive and evidence and index,"请选择基板候选、正式证据目录及索引 SHA")
        data = open_run(candidate,evidence,index)
        try:
            yield Sequence(data,candidate=candidate,evidence=evidence)
        finally:
            data.close()
    else:
        with apdl_post.sequence(archive=archive,candidate=candidate,evidence=evidence,index=index) as source:
            yield source


def export(source, step, destination, *, key=None, material=None, style=None, section=None):
    """Reuse a complete matching package in the chosen export directory."""
    dest = apdl_post.target_path(destination)
    frame = source.dataset.frame(step-1)
    key = key or ("SXX" if frame.displacement is not None else "temperature")
    row = list(source.timeline())[step-1]
    style = style or apdl_post_macros.Style()
    expected_section = "\n".join(apdl_post_macros.section_commands(*section)) if section else None
    for folder in dest.parent.glob("apdl_post_frame_*"):
        manifest = folder/apdl_post.MANIFEST
        if (not manifest.is_file() or folder.is_symlink() or folder.resolve() != folder
                or manifest.resolve() != manifest):
            continue
        try:
            info = project.load_json(manifest)
            if (info["schema"] != apdl_post.SCHEMA or info["dataset"] != source.dataset.key
                    or info["frame_sha256"] != frame.source_sha256 or info["result_frame"] != row
                    or info["quantity"] != key or info["material_filter"] != material
                    or project.encoded(info["style"]) != project.encoded(asdict(style))):
                continue
            actual_files = {p.name for p in folder.iterdir() if p.is_file()}
            require(set(info["files"]) | {apdl_post.MANIFEST} == actual_files, "导出包内容变化")
            require(("wb_section.mac" in actual_files) == bool(section), "截面定义不同")
            if section:
                require((folder/"wb_section.mac").read_text("ascii").strip() == expected_section,
                        "截面定义不同")
            for name, digest in info["files"].items():
                item = folder/name
                require(Path(name).name == name and item.resolve() == item, "导出包路径无效")
                verified_sha(item,digest)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError):
            continue
        return info | {"export_directory":str(folder), "duplicate_reused":True}
    info = apdl_post.export(source,step,dest,key=key,material=material,style=style,section=section)
    return info | {"export_directory":str(dest), "duplicate_reused":False}
