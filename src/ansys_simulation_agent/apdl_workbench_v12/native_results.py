"""Read the signed nozzle-source result without editing the earlier frozen readers."""

from fractions import Fraction
import json
from pathlib import Path

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_workbench import project
from ansys_simulation_agent.apdl_workbench_v11 import result_access

from . import laser_release


class NozzleThermal(result_access.NativeThermal):
    """The V1.2 release uses the same formal POST and field layout with different input pins."""

    def __init__(self, candidate, evidence, digest):
        self.candidate = candidate = project_path(candidate)
        self.evidence = evidence = project_path(evidence)
        require(evidence.parent == smp.RUNS,"请选择该次运行的原生证据目录")
        index = evidence/"NATIVE_EVIDENCE_SHA256_INDEX.json"
        self.identity = verified_sha(index,digest.upper())
        self.pins = project.load_json(index)["files"]
        release = laser_release.verify(candidate)
        self.release_sha = sha_file(candidate/"OFFLINE_RELEASE.json")
        receipt_file = evidence/"BATCH_NATIVE_RECEIPT.json"
        receipt = json.loads(self.read(receipt_file))
        self.work = Path(receipt["work"]).resolve(strict=True)
        self.count = receipt["committed_steps"]
        require(self.work.parent == storage.storage_paths().mapdl_run_root.resolve()
                and type(self.count) is int and 1 <= self.count <= release["expected_solves"] and receipt["data_integrity"],
                "该运行缺少可回读的正式 POST 或受控工作目录")
        claim = receipt["claim"]
        claim_file = project_path(claim["path"])
        require(claim_file.parent == smp.CLAIMS, "原生运行不在单次启动登记中")
        verified_sha(claim_file,claim["sha256"])
        binding = project.load_json(claim_file)
        require(binding == claim["binding"] and binding["scope"] == release["scope"]
                and binding["release_sha256"] == self.release_sha
                and binding["entry_sha256"] == sha_file(candidate/"batch_entry.py")
                and binding["work"] == str(self.work) and binding["evidence_root"] == str(evidence),
                "正式 POST 的工作目录或候选身份不匹配")
        self.key = release["case_id"]
        self.model_input_sha256 = release["model"]["payload_sha256"]
        self.model,_ = laser_release.load_model(candidate,release)
        self.chain, self.series = [], []
        parent = None
        for step in range(1,self.count+1):
            tag = f"{step:03d}"
            filename = self.work/f"joint_commit{tag}.json"
            commit = json.loads(self.read(filename))
            require(commit["status"]=="POST_ACK_COMMITTED" and commit["physical_step"]==step
                    and commit["parent_commit_sha256"]==parent and commit["creator_release_sha256"]==self.release_sha
                    and Fraction(commit["physical_time_s"])==self.model.interval(step).right_s
                    and self.read(self.work/f"gpost{tag}.ok").strip()==b"BALLOW=1",
                    f"第 {step} 步缺少与该候选绑定的 POST 提交")
            for name,entry in commit["native_checkpoint"].items():
                require(name in {f"check{tag}.db",f"check{tag}.rth"}
                        and self.pins[str(self.work/name)]==entry["sha256"], "原生检查点与已提交索引不匹配")
            self.chain.append(commit)
            self.series.append(json.loads(self.read(self.work/f"dual{tag}.json")))
            parent = self.pins[str(filename)]
        self.metadata = {"frames":self.count,"expected_frames":self.model.steps,"native_solves":receipt["SOLVE_calls"],
                         "science":receipt["scientific_status"],"native_completion":receipt["native_completion"],
                         "engineering":receipt["status"],"source_receipt":str(receipt_file),
                         "evidence_index_sha256":self.identity,"release_sha256":self.release_sha,
                         "structure_input_ready":False}


def open_native(candidate, evidence, digest):
    if laser_release.follows(candidate):
        return result_access.Frames(NozzleThermal(candidate,evidence,digest))
    return result_access.open_native(candidate,evidence,digest)
