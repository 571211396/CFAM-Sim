"""Clean detached scratch and retire explicitly selected, completed TEST data."""

from pathlib import Path
import re
import stat

import psutil

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_platform_phase3.history import require, verified_sha
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_workbench import project


RECORD = "TEST_RESULTS_RETIRED.json"
INDEX = "NATIVE_EVIDENCE_SHA256_INDEX.json"
SOLVER = re.compile(r"(?:ansys\d+(?:_mpi)?|mapdl|ansyscl|ans\.dpf\.grpc|mpiexec)\.exe",re.I)
PAYLOAD = re.compile(
    r"(?:check\d+\.(?:db|rth)|(?:joint|field)\d+\.npz|(?:temp|t|live|hgen|seed)\d+\.txt|"
    r"dpf_startup_check\.(?:db|rth))", re.I,
)
PRODUCTION_PAYLOAD = re.compile(r"(?:mat|esys|nhgen|nvol|sid|area|flux)\d+\.txt", re.I)
TEMPORARY = re.compile(r"[\w.-]+\.(?:tmp|rnd|dspsymb|dsp)",re.I)


def detached(report):
    return (report.get("status") in {"NATIVE_PROCESS_VERIFIED","INDEPENDENT_DOMAIN_REVIEW_REQUIRED"}
            and report.get("native_completion") == "WINDOW_COMPLETE"
            and report.get("scientific_status") == "FULL_PROCESS_JOINT_SCIENCE_VERIFIED"
            and all(report.get(name) is True for name in ("safe_drain","data_integrity","monitor_closed"))
            and not report.get("resource_fault") and not report.get("failures"))


def idle():
    require(not any(SOLVER.fullmatch(p.info["name"] or "") for p in psutil.process_iter(["name"])),
            "存在 ANSYS、DPF 或许可证客户端进程，清理已停止")


def directory(path, parent):
    path = Path(path)
    require(path.is_dir() and path.resolve(strict=True)==path and path.parent==parent.resolve(strict=True),
            "工作目录身份或存储归属不符")
    return path


def regular(path):
    item = path.lstat()
    require(stat.S_ISREG(item.st_mode) and not item.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT,
            f"文件类型或身份不允许清理。{path.name}")
    return item


def scratch(report, evidence, candidate):
    if not detached(report):
        return {"status":"PRESERVED_CLOSURE_NOT_PROVEN","files_removed":0,"bytes_removed":0}
    idle()
    policy = storage.storage_paths()
    work = directory(report["work"],policy.mapdl_run_root)
    require(work.name.startswith(candidate.name+"_"),"临时目录不属于已关闭运行")
    guard = project.load_json(evidence.directory/"STORAGE_GUARD.json")
    location = directory(guard["temporary_directory"],policy.mapdl_temp_root)
    require(location.name==work.name,"临时目录和运行身份不一致")
    pins = project.load_json(evidence.directory/INDEX)["files"]
    paths = [p for p in location.iterdir() if TEMPORARY.fullmatch(p.name) and str(p) not in pins]
    return {"status":"DETACHED_SCRATCH_CLEANED",**delete_exact(paths)}


def delete_exact(paths):
    removed, size, failed = 0, 0, []
    for path in paths:
        try:
            item = regular(path)
            path.unlink()
            removed += 1
            size += item.st_size
        except (OSError,ValueError,RuntimeError) as error:
            failed.append({"file":path.name,"reason":str(error)})
    return {"files_removed":removed,"bytes_removed":size,"unremoved":failed}


def test_run(candidate, evidence, digest, *, apply=False):
    from . import track_release

    candidate = Path(candidate).resolve(strict=True)
    evidence = directory(Path(evidence).resolve(strict=True),smp.RUNS)
    release = track_release.verify(candidate)
    require(release.get("retention",{}).get("profile")=="TEST", "只允许清理使用 TEST 保存策略的运行")
    require(not (evidence/RECORD).exists(), "该测试结果已经退役")
    index = evidence/INDEX
    verified_sha(index,digest.upper())
    pins = project.load_json(index)["files"]
    receipt = evidence/"BATCH_NATIVE_RECEIPT.json"
    verified_sha(receipt,pins[str(receipt)])
    report = project.load_json(receipt)
    require(detached(report),"工程关闭或科学结果未证明，保留原始数据")
    claim = report["claim"]
    claim_file = Path(claim["path"])
    verified_sha(claim_file,claim["sha256"])
    require(claim_file.parent==smp.CLAIMS and project.load_json(claim_file)==claim["binding"]
            and claim["binding"]["scope"]==release["scope"]
            and claim["binding"]["evidence_root"]==str(evidence)
            and claim["binding"]["work"]==report["work"],"运行收据和单次启动身份不一致")
    verified_sha(candidate/"OFFLINE_RELEASE.json",claim["binding"]["release_sha256"])
    work = directory(report["work"],storage.storage_paths().mapdl_run_root)
    require(work.name.startswith(candidate.name+"_"),"运行目录不属于签名测试候选")
    payloads = (PAYLOAD,PRODUCTION_PAYLOAD) if release.get("process_policy")==track_release.PRODUCTION_POLICY else (PAYLOAD,)
    candidates = (Path(name) for name in pins)
    paths = sorted(p for p in candidates if p.parent==work and any(expr.fullmatch(p.name) for expr in payloads))
    sizes = {p:regular(p).st_size for p in paths}
    result = {"status":"DRY_RUN","scope":release["scope"],"original_index_sha256":digest.upper(),
              "files_selected":len(paths),"bytes_selected":sum(sizes.values())}
    if apply:
        smp.configure(candidate)
        with smp.launch_lock():
            idle()
            marker = evidence/RECORD
            require(not marker.exists(),"该测试结果已经退役")
            for path in paths:
                verified_sha(path,pins[str(path)])
            working = evidence/"TEST_RESULTS_RETIREMENT_PENDING.json"
            project.write_exclusive(working,result | {"status":"RETIREMENT_IN_PROGRESS"})
            outcome = delete_exact(paths)
            result.update(outcome,status="PARTIAL_TEST_RETIREMENT" if outcome["unremoved"] else "RETIRED_TEST_RESULTS")
            project.write_exclusive(marker,result)
            working.unlink()
    return result
