"""Continue a production thermal run from a certified checkpoint after a resource stop."""

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase6 import native_release
from ansys_simulation_agent.apdl_platform_production import accepted_recovery
from ansys_simulation_agent.apdl_platform_phase2.native import TimedMonitor as FaultTracingMonitor
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.surface import save_lines
from ansys_simulation_agent.apdl_workbench import native, project
from ansys_simulation_agent.apdl_workbench_v11 import recovery

from . import post, production_recovery, result_cleanup, track_release
from .production_runtime import Monitor as ProductionMonitor, SurfaceReadback


PREFIX = "wb13_substrate_continue_"
POLICY = "WORKBENCH_SUBSTRATE_PRODUCTION_RESOURCE_STOP_RESUME_V1"
FAULT = "RuntimeError: No fresh completed resource sample"
ENTRY = track_release.PRODUCTION_ENTRY.replace("apdl_workbench_v13.track_release", "apdl_workbench_v13.production_resume")
RECEIPT = "BATCH_NATIVE_RECEIPT.json"
INDEX = "NATIVE_EVIDENCE_SHA256_INDEX.json"


class Monitor(ProductionMonitor, FaultTracingMonitor):
    """Keep the live limits and use the production sampler's existing fault trace."""


def source_run(candidate, evidence, index):
    source = post.Dataset(candidate, evidence, index)
    base = project.load_json(source.candidate / "OFFLINE_RELEASE.json")
    report = json.loads(source.read(source.evidence / RECEIPT))
    shut = json.loads(source.read(source.evidence / "JOB_EXIT_AFTER_STOP.json"))
    progress = json.loads(source.read(source.evidence / "SOLVE_PROGRESS.json"))
    require(getattr(source.model, "production", False) and source.model.doc["mode"] == "DEPOSITION_THERMAL"
            and base["process_policy"] == track_release.PRODUCTION_POLICY
            and report["status"] == "FAIL_OR_BLOCKED" and report["native_completion"] == "NOT_PROVEN"
            and 0 < source.count < source.model.steps and report["MAPDL_launches"] == 1
            and report["resource_fault"] == FAULT and report["failures"].keys() == {"run"}
            and FAULT in report["failures"]["run"]["detail"]
            and report["monitor_closed"] and report["data_integrity"] and report["safe_drain"] is False
            and report["shutdown"] == "CONTROLLED_TERMINATION", "父运行不满足资源硬停续算范围")
    require(shut["controlled_termination"] and shut["job_drained_and_retained_processes_signalled"]
            and shut["all_kernel_member_exit_codes_proven"] and shut["inspection_error"] is None
            and shut["kernel_active_count"] == shut["kernel_terminated_for_limit_count"] == 0,
            "父运行的受控 Job 排空和退出未证明")
    licenses = report["licenses"]
    _, before, _ = accepted_recovery.authenticated_license(source.evidence, "PRELAUNCH", licenses["before"], source.pins)
    _, after, _ = accepted_recovery.authenticated_license(source.evidence, "POSTRUN", licenses["after"], source.pins)
    require(licenses["before"] == licenses["after"] and licenses["after"]["in_use"] == 0
            and before["finished_monotonic_ns"] < shut["termination_requested_monotonic_ns"] < after["started_monotonic_ns"],
            "许可证归还尚无独立时间及数量证明")
    for phase in ("PRELAUNCH", "POSTRUN"):
        audit = json.loads(source.read(source.evidence / f"JOINT_{phase}_INTEGRITY.json"))
        require(audit["status"] == "PASS" and audit["files"] == base["runtime_inputs"], "父运行的冻结输入保护未证明")
    prefix = list(range(1, source.count + 1))
    require(source.count <= progress["native_solve_converged"] <= source.count + 1
            and progress["native_solve_started"] == progress["native_solve_converged"]
            and progress["native_output_complete_scan"] and not progress["native_run_completed_footer"]
            and progress["outstanding_export_error"] is None
            and all(progress[key][:source.count] == prefix for key in
                    ("native_exported_step_numbers", "scientifically_verified_steps", "committed_POST_steps"))
            and source.pins[str(source.work / "batch2a.out")] == progress["native_progress_sha256"],
            "父运行的完整原生重叠前缀不一致")
    require(all(row["physical_enthalpy_pass"] for row in source.series), "存在未通过能量门的父步")
    point = report["recovery_points"][-1]
    step = point["step"]
    manifest = source.work / f"joint_commit{source.model.tag(step)}.json"
    require(step == max(i for i in source.model.checkpoints if i <= source.count)
            and Path(point["path"]) == manifest and source.pins[str(manifest)] == point["sha256"],
            "最近的原生恢复点身份不同")
    state, coupler = recovery.restore(source, step)
    return source, state, coupler, base, point


def binding(source, point):
    return {"candidate": str(source.candidate), "evidence": str(source.evidence), "index_sha256": source.identity,
            "release_sha256": source.release_sha, "checkpoint_step": point["step"],
            "checkpoint_commit_sha256": point["sha256"], "prior_formal_through": source.count}


def load_model(root, release):
    ref = release["resume"]
    source, state, coupler, _, point = source_run(ref["candidate"], ref["evidence"], ref["index_sha256"])
    require(ref == binding(source, point), "恢复源身份、检查点或正式前缀改变")
    source.model.interrupted_source = source, state
    return source.model, coupler


def window(model, work, rows, limit, logs, worker, release, digest, coupler, contract, reference):
    from signed_workbench_window import ProcessWindow

    source, state = model.interrupted_source

    class Resume(SurfaceReadback, ProcessWindow):
        def accept_post(self, monitor, path, data, pin, row):
            timing = super().accept_post(monitor, path, data, pin, row)
            if self.step <= source.count:
                item = production_recovery.compare_overlap(source, self.pending.state, self.seed, self.pending.energy_increment)
                target = self.work / f"overlap{self.case.tag(self.step)}.json"
                project.write_exclusive(target, item)
                monitor.publish(target, "CHECKED_NATIVE_SAME_THREAD_OVERLAP")
                self.overlap.append(item)
            return timing

        def final_science(self):
            report = super().final_science()
            require([r["step"] for r in self.overlap] == list(range(state.step + 1, source.count + 1)),
                    "同线程重叠原生对照不完整")
            return report | {"resume_source": release["resume"], "same_thread_overlap": self.overlap}

    case = production_recovery.ReplayCase(model, model.steps, release["checkpoint_steps"], release["resources"])
    result = Resume(case, work, rows, limit, logs, worker, release, digest, coupler, contract, reference)
    require(result.joint.parent_identity == state.parent_identity and state.step + 1 == release["window"]["first"],
            "恢复状态与当前科学合同或物理步不一致")
    result.joint, result.step = state, state.step + 1
    result.records = [record["native_POST"] | {"commit_sha256": source.pins[str(source.work / f"joint_commit{model.tag(i)}.json")]}
                      for i, record in enumerate(source.chain[:state.step], 1)]
    result.receipts = list(source.series[:state.step])
    result.overlap = []
    return result


def progress(operator, monitor, release):
    from ansys_simulation_agent.apdl_platform_phase2.native import progress as observe

    raw = observe(operator, monitor, release)
    ack = raw["committed_POST_steps"]
    complete = [step for step in ack if operator is not None and step <= operator.joint.step
                and monitor.work / f"joint_commit{operator.case.tag(step)}.json" in monitor.publications]
    return raw | {"strict_POST_ACK_steps": ack, "committed_POST_steps": complete}


def engine(body):
    code = production_recovery.engine(body)
    return native_release.substitute(code, ((
        "from ansys_simulation_agent.apdl_workbench_v13.production_recovery import load_model",
        "from ansys_simulation_agent.apdl_workbench_v13.production_resume import load_model"), (
        "from ansys_simulation_agent.apdl_workbench_v13.production_recovery import window as ProcessWindow",
        "from ansys_simulation_agent.apdl_workbench_v13.production_resume import window as ProcessWindow"), (
        "from ansys_simulation_agent.apdl_platform_phase2.native import TimedMonitor, progress",
        "from ansys_simulation_agent.apdl_workbench_v13.production_resume import progress"), (
        "from ansys_simulation_agent.apdl_workbench_v13.production_runtime import Monitor as TimedMonitor, locked_reference",
        "from ansys_simulation_agent.apdl_workbench_v13.production_runtime import locked_reference\n"
        "from ansys_simulation_agent.apdl_workbench_v13.production_resume import Monitor as TimedMonitor"),),
        "keep the original resource gates and capture the live sampler stack on a fault")


def selected_decks(model, first, last):
    marks = tuple(sorted({first, *(step for step in model.checkpoints if step >= first)}))
    case = production_recovery.ReplayCase(model, model.steps, marks, model.resources)
    # Commands are bound to the original model, including its full film interval tree.
    # The opening checkpoint is the only new persisted native state.
    original = model.checkpoints
    model.checkpoints = marks
    try:
        decks = production_recovery.replay_decks(model, first, last)
        rows = [row | {"checkpoint": row["step"] in marks} for row in model.rows()]
    finally:
        model.checkpoints = original
    return case, decks, rows


def opening_archive(source, step, read_seconds):
    tag = source.model.tag(step)
    files = {key: source.work / f"check{tag}.{key}" for key in ("db", "rth")}
    files["temperature"] = source.work / f"t{tag}.txt"
    item = source.series[step - 1]
    proof = item["checkpoint"]["readback"]
    return {key: {"path": str(p), "sha256": source.pins[str(p)]} for key, p in files.items()} | {
        "nodes": proof["nnod"], "elements": proof["nelm"], "native_time_s": item["native_local_dt_s"],
        "read_seconds": read_seconds, "archive_bytes": sum(p.stat().st_size for p in files.values()),
    }


def pressure_proof(path, source, caps):
    data = project.load_json(path)
    require(data["source_index_sha256"] == source.identity and data["MAPDL_launches"] == 0
            and data["freshness_limit_s"] == caps["sample_freshness_seconds"] == 8
            and data["workspace_projected_files"] >= data["continuation_estimated_files"]
            and max(data["max_completed_sample_s"], data["max_completed_sample_gap_s"]) < data["freshness_limit_s"]
            and data["real_workspace_samples"] > 1 and data["projected_samples"] > 1
            and data["concurrent_fsynced_writes"] > 1, "续算需要同一父运行实体目录及预计文件规模的实际采样证据")
    return {"path": str(path), "sha256": sha_file(path)}


def publish(candidate, evidence, index, pressure):
    from ansys_simulation_agent.apdl_platform.paths import project_path

    smp.configure(candidate)
    source, state, _, base, point = source_run(candidate, evidence, index)
    prior = binding(source, point)
    first, last = state.step + 1, source.model.steps
    caps = base["resources"]
    pressure = pressure_proof(project_path(pressure), source, caps)
    archive = opening_archive(source, state.step, caps["DPF_read_seconds"])
    case, decks, rows = selected_decks(source.model, first, last)
    # Signed native reference and all issued per-step commands stay independently reproducible.
    budget = production_recovery.replay_budget(case, decks, first, last, caps)
    require(budget["conditional_working_estimate_bytes"] + archive["archive_bytes"] <= caps["working_bytes"],
            "恢复、DPF 和逐步场数据超出原工作数据预算")
    stamp = project.identity([prior, pressure, sha_file(__file__)])[:12].lower()
    name = PREFIX + stamp
    root = smp.CANDIDATES / name
    if root.is_dir():
        verify(root)
        return root
    with TemporaryDirectory(dir=smp.CANDIDATES, prefix=".wb13_continue_") as directory:
        stage = Path(directory).resolve(strict=True)
        require(stage.parent == smp.CANDIDATES.resolve() and stage.name.startswith(".wb13_continue_"),
                "续算暂存目录越界")
        output = stage / name
        (output / "thermal").mkdir(parents=True)
        (output / "config").mkdir()
        for filename in ("atomic_ack.py", native.WINDOW, native.WORKER, "NATIVE_MESH.json"):
            shutil.copyfile(source.candidate / filename, output / filename)
        (output / "batch_entry.py").write_text(ENTRY, encoding="ascii", newline="\n")
        (output / "config/ack_case.toml").write_text(f"[numerical]\nmax_steps = {last}\n", encoding="ascii", newline="\n")
        text = engine((source.candidate / native_release.ENGINE).read_text("utf-8"))
        compile(text, native_release.ENGINE, "exec")
        (output / native_release.ENGINE).write_text(text, encoding="utf-8", newline="\n")
        for filename, lines in decks.items():
            save_lines(output / "thermal" / filename, lines)
        project.write_exclusive(output / "thermal/STEP_EQUIVALENCE.json", rows)
        live = runtime_pins(source, base, first, archive, pressure)
        files = live | {str(root / p.relative_to(output)): sha_file(p) for p in output.rglob("*") if p.is_file()}
        release = base | {"case_id": name, "scope": name.upper() + "_SINGLE_RUN", "version": name.upper() + "_R1",
                          "process_policy": POLICY, "resume": prior, "files": files, "runtime_inputs": live,
                          "archive_preflight": archive, "resource_pressure": pressure,
                          "expected_solves": last - first + 1, "window": {"first": first, "last": last, "global_steps": last},
                          "checkpoint_steps": list(case.checkpoints), "overlap_limits": production_recovery.LIMITS,
                          "resource_estimate": budget, "storage_class": budget["storage_class"]}
        project.write_exclusive(output / "OFFLINE_RELEASE.json", release)
        project.write_exclusive(output / "SINGLE_RUN_REQUEST.json", request(output, root, release))
        output.rename(root)
    verify(root)
    return root


def runtime_pins(source, base, first, archive, pressure):
    live = production_recovery.source_files(source, base, first - 1, source.count)
    for name in ("JOB_EXIT_AFTER_STOP.json", "SOLVE_PROGRESS.json", "JOINT_PRELAUNCH_INTEGRITY.json",
                 "JOINT_POSTRUN_INTEGRITY.json", "RESOURCE_SAMPLES.jsonl", "LICENSE_PRELAUNCH_RAW.json", "LICENSE_POSTRUN_RAW.json"):
        path = str(source.evidence / name)
        live[path] = source.pins[path]
    for key in ("db", "rth", "temperature"):
        live[archive[key]["path"]] = archive[key]["sha256"]
    paths = (Path(__file__).resolve(), Path(post.__file__).resolve(), Path(recovery.__file__).resolve(),
             Path(sys.modules[FaultTracingMonitor.__module__].__file__).resolve(), Path(accepted_recovery.__file__).resolve())
    live.update({str(p): sha_file(p) for p in paths})
    live[pressure["path"]] = pressure["sha256"]
    return live


def request(current, root, release):
    return native_release.request(current, release) | {
        "candidate": str(root), "entry": str(root / "batch_entry.py"), "release": str(root / "OFFLINE_RELEASE.json"),
        "resume": release["resume"], "window": release["window"], "overlap_limits": release["overlap_limits"],
        "resource_pressure": release["resource_pressure"], "budget": release["resource_estimate"],
    }


def verify(root):
    root = Path(root).resolve(strict=True)
    meta = project.load_json(root / "OFFLINE_RELEASE.json")
    require(root.parent == smp.CANDIDATES and root.name.startswith(PREFIX) and root.name == meta["case_id"]
            and meta["scope"] == root.name.upper() + "_SINGLE_RUN" and meta["version"] == root.name.upper() + "_R1"
            and meta["process_policy"] == POLICY and meta["MAPDL_launches"] == meta["SOLVE_calls"] == 0,
            "续算发布目录、单次范围或启动计数错误")
    ref = meta["resume"]
    source, state, _, base, point = source_run(ref["candidate"], ref["evidence"], ref["index_sha256"])
    first, last = state.step + 1, source.model.steps
    caps = base["resources"]
    pressure = pressure_proof(Path(meta["resource_pressure"]["path"]), source, caps)
    archive = opening_archive(source, state.step, caps["DPF_read_seconds"])
    case, decks, rows = selected_decks(source.model, first, last)
    budget = production_recovery.replay_budget(case, decks, first, last, caps)
    actual = {str(p): sha_file(p) for p in root.rglob("*") if p.is_file()
              and p not in {root / "OFFLINE_RELEASE.json", root / "SINGLE_RUN_REQUEST.json"}}
    live = runtime_pins(source, base, first, archive, pressure)
    require(ref == binding(source, point) and meta["resource_pressure"] == pressure and meta["archive_preflight"] == archive
            and meta["runtime_inputs"] == live and meta["files"] == live | actual and meta["resources"] == caps
            and all(meta[key] == base[key] for key in ("code", "model", "master", "backend", "engineering_policy", "closeout_policy",
                    "science_limits", "compact", "storage_class", "native_preflight_reference"))
            and meta["window"] == {"first": first, "last": last, "global_steps": last} and meta["expected_solves"] == last - first + 1
            and meta["checkpoint_steps"] == list(case.checkpoints) and meta["overlap_limits"] == production_recovery.LIMITS
            and meta["resource_estimate"] == budget and budget["conditional_working_estimate_bytes"] + archive["archive_bytes"] <= caps["working_bytes"],
            "续算与父运行的物理、资源或采样合同不一致")
    for path, fingerprint in live.items():
        verified_sha(path, fingerprint)
    require({p.name: p.read_text("ascii").splitlines() for p in (root / "thermal").glob("*.inp")} == decks
            and sum(lines.count("SOLVE") for lines in decks.values()) == meta["expected_solves"]
            and (root / "batch_entry.py").read_text("ascii") == ENTRY
            and (root / "config/ack_case.toml").read_text("ascii") == f"[numerical]\nmax_steps = {last}\n"
            and (root / native_release.ENGINE).read_text("utf-8") == engine((source.candidate / native_release.ENGINE).read_text("utf-8"))
            and project.encoded(project.load_json(root / "thermal/STEP_EQUIVALENCE.json")) == project.encoded(rows)
            and all(actual[str(root / name)] == base["files"][str(source.candidate / name)]
                    for name in ("atomic_ack.py", native.WINDOW, native.WORKER, "NATIVE_MESH.json"))
            and project.load_json(root / "SINGLE_RUN_REQUEST.json") == request(root, root, meta),
            "续算 APDL、核验脚本或批准对象不一致")
    return meta


def run_argv(candidate, grant, digest, evidence):
    require(grant and digest and evidence, "续算必须使用独立批准及新证据目录")
    path = Path(candidate).resolve(strict=True)
    return [sys.executable, "-I", "-B", "-X", "utf8", str(path / "batch_entry.py"), "--native-coupled",
            "--approval-file", str(grant), "--approval-sha256", digest, "--evidence-root", str(evidence)]


def entry(root):
    cli = argparse.ArgumentParser(description=__doc__)
    choice = cli.add_mutually_exclusive_group(required=True)
    choice.add_argument("--plan", action="store_true")
    choice.add_argument("--native-coupled", action="store_true")
    for field in ("approval-file", "approval-sha256", "evidence-root"):
        cli.add_argument("--" + field)
    args = cli.parse_args()
    root = Path(root).resolve(strict=True)
    smp.configure(root)
    meta = verify(root)
    if args.plan:
        result = request(root, root, meta)
    else:
        from ansys_simulation_agent.apdl_platform.paths import project_path

        grant = smp.approved_grant(root, meta, args.approval_file, args.approval_sha256)
        require(grant.get("process_policy_approval") == POLICY
                and grant.get("production_closeout_policy") == meta["closeout_policy"] and args.evidence_root,
                "批准记录未绑定资源硬停续算及退出策略")
        spec = importlib.util.spec_from_file_location("signed_production_resume", root / native_release.ENGINE)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        with smp.launch_lock():
            evidence = smp.Evidence(project_path(args.evidence_root))
            result = runner.run(root, meta, grant, evidence)
            try:
                clean = result_cleanup.scratch(result, evidence, root)
            except (OSError, RuntimeError, ValueError, KeyError) as error:
                clean = {"status": "PRESERVED_SCRATCH_CHECK_FAILED", "reason": str(error)}
            evidence.write_json("DETACHED_SCRATCH_RETENTION.json", clean)
    print(project.encoded(result).decode("utf-8"), end="")
    return 0 if args.plan or result["status"] == "NATIVE_PROCESS_VERIFIED" else 2
