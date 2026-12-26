"""Read a substrate continuation as one clock with two authenticated result sources."""

from contextlib import contextmanager
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_workbench import project
from ansys_simulation_agent.apdl_workbench_v11 import result_access
from ansys_simulation_agent.apdl_workbench_v12.apdl_post_sources import Sequence

from . import post, production_resume, result_cleanup


def follows(candidate):
    return candidate is not None and Path(candidate).name.startswith(production_resume.PREFIX)


class Dataset(result_access.ResumeDataset):
    def __init__(self, candidate, evidence, digest):
        self.candidate, self.evidence = project_path(candidate), project_path(evidence)
        require(follows(self.candidate) and self.candidate.parent == smp.CANDIDATES and self.evidence.parent == smp.RUNS,
                "请选择工作台续算候选和对应的原生证据目录")
        require(not any((self.evidence / name).is_file() for name in
                        (result_cleanup.RECORD, "TEST_RESULTS_RETIREMENT_PENDING.json")), "该结果已退役或正在退役")
        index = self.evidence / production_resume.INDEX
        self.identity = verified_sha(index, digest.upper())
        indexed = project.load_json(index)
        self.pins = indexed["files"]
        receipt_path = self.evidence / production_resume.RECEIPT
        receipt = json.loads(self.read(receipt_path))
        release_path = self.candidate / "OFFLINE_RELEASE.json"
        release = project.load_json(release_path)
        self.release_sha = sha_file(release_path)
        require(release["process_policy"] == production_resume.POLICY and release["case_id"] == self.candidate.name
                and receipt["status"] == indexed["status"] and receipt["MAPDL_launches"] == 1
                and receipt["data_integrity"] and receipt["monitor_closed"], "缺少续算原生回执或发布完整性证据")
        self.work = Path(receipt["work"]).resolve(strict=True)
        claim = receipt["claim"]
        claim_id = sha256((release["scope"] + ":" + self.release_sha).encode("ascii")).hexdigest().upper()
        claim_path = project_path(claim["path"])
        require(claim_path == smp.CLAIMS / f"{claim_id}.json"
                and self.work.parent == storage.storage_paths().mapdl_run_root.resolve(), "续算工作目录或启动登记不匹配")
        verified_sha(claim_path, claim["sha256"])
        registered = project.load_json(claim_path)
        require(registered == claim["binding"] and registered["scope"] == release["scope"]
                and registered["version"] == release["version"] and registered["release_sha256"] == self.release_sha
                and registered["entry_sha256"] == sha_file(self.candidate / "batch_entry.py")
                and registered["work"] == str(self.work) and registered["evidence_root"] == str(self.evidence),
                "续算证据与签名候选不一致")

        smp.configure()
        ref = release["resume"]
        self.original, state, _, _, point = production_resume.source_run(ref["candidate"], ref["evidence"], ref["index_sha256"])
        require(ref == production_resume.binding(self.original, point), "续算的父检查点身份已改变")
        self.model = self.original.model
        self.model_input_sha256 = self.original.model_input_sha256
        self.key = release["case_id"]
        window = release["window"]
        self.first, self.count = window["first"], receipt["committed_global_step"]
        physical = list(range(self.first, self.count + 1))
        require(1 <= self.first == state.step + 1 <= self.count <= window["last"] == window["global_steps"] == self.model.steps
                and self.model_input_sha256 == release["model"]["payload_sha256"]
                and receipt["committed_steps"] == len(physical) <= receipt["SOLVE_calls"] <= release["expected_solves"]
                and receipt["progress"]["committed_POST_steps"] == physical, "续算的物理步或正式 POST 清单不连续")
        complete = receipt["native_completion"] == "WINDOW_COMPLETE"
        if complete:
            require(self.count == window["last"] and receipt["SOLVE_calls"] == len(physical) == release["expected_solves"],
                    "原生全程完成标志与物理窗口不一致")
        contract = self.read(self.evidence / "JOINT_CONTRACT.json")
        original_contract = self.original.read(self.original.evidence / "JOINT_CONTRACT.json")
        require(json.loads(contract) == json.loads(original_contract), "续算科学状态合同与原运行不同")

        self.chain = list(self.original.chain[:state.step])
        self.series = list(self.original.series[:state.step])
        self.overlaps = []
        parent = ref["checkpoint_commit_sha256"]
        marks = set(release["checkpoint_steps"])
        for step in physical:
            tag = self.model.tag(step)
            path = self.work / f"joint_commit{tag}.json"
            record = json.loads(self.read(path))
            ledger = json.loads(self.read(self.work / f"dual{tag}.json"))
            require(record["status"] == "POST_ACK_COMMITTED" and record["physical_step"] == ledger["step"] == step
                    and record["creator_release_sha256"] == self.release_sha and record["parent_commit_sha256"] == parent
                    and Fraction(record["physical_time_s"]) == Fraction(ledger["physical_time_s"]) == self.model.interval(step).right_s
                    and self.read(self.work / f"gpost{tag}.ok").strip() == b"BALLOW=1"
                    and ledger["physical_enthalpy_pass"], "续算的时间、提交链或热量验收证据不一致")
            files = record["native_checkpoint"]
            expected = {f"check{tag}.db", f"check{tag}.rth"} if step in marks else set()
            require(set(files) == expected and all(self.pins[str(self.work / name)] == pin["sha256"] for name, pin in files.items()),
                    "续算检查点的 DB/RTH 文件身份不一致")
            if step <= self.original.count:
                compare = json.loads(self.read(self.work / f"overlap{tag}.json"))
                limits = release["overlap_limits"]
                require(compare["step"] == step and compare["limits"] == limits and compare["errors"].keys() == limits.keys()
                        and all(0 <= value <= limits[key] for key, value in compare["errors"].items())
                        and compare["original_commit_sha256"] == self.original.pins[str(self.original.work / path.name)],
                        "续算原生重叠结果缺少对应的已验收对照")
                self.overlaps.append(compare)
            self.chain.append(record)
            self.series.append(ledger | {"source_window": "CONTINUATION"})
            parent = self.pins[str(path)]
        self.metadata = {"frames": self.count, "expected_frames": self.model.steps, "global_project_steps": self.model.steps,
                         "native_continuation_SOLVE": receipt["SOLVE_calls"], "original_prefix_steps": state.step,
                         "overlap_steps_verified": len(self.overlaps), "native_checkpoint_count": sum(bool(x["native_checkpoint"]) for x in self.chain),
                         "native_completion": receipt["native_completion"], "science": receipt["scientific_status"],
                         "engineering": receipt["status"], "source_receipt": str(receipt_path),
                         "release_sha256": self.release_sha, "evidence_index_sha256": self.identity,
                         "origin_evidence_index_sha256": self.original.identity, "structure_input_ready": False}


def open_run(candidate, evidence, digest):
    if follows(candidate):
        return result_access.Frames(Dataset(candidate, evidence, digest))
    return post.open_run(candidate, evidence, digest)


@contextmanager
def sequence(*, archive=None, candidate=None, evidence=None, index=None):
    if not follows(candidate):
        with post.sequence(archive=archive, candidate=candidate, evidence=evidence, index=index) as source:
            yield source
        return
    require(not archive and evidence and index, "请选择续算候选、证据目录和索引 SHA")
    data = open_run(candidate, evidence, index)
    try:
        yield Sequence(data, candidate=candidate, evidence=evidence)
    finally:
        data.close()
