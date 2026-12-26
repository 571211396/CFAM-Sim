"""Run the production Batch-SMP thermochemical window with the shared gates."""

import argparse
from contextlib import ExitStack, closing
from dataclasses import asdict
import json
from pathlib import Path
import re
import shutil
import time
import traceback

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_bpr_r2.logs import StreamingLogs
from ansys_simulation_agent.apdl_bpr_r3.job_exit import EXIT_CONFIRM_SECONDS, TrackedJob
from ansys_simulation_agent.apdl_bpr_r3.resident import ResidentReader
from ansys_simulation_agent.apdl_bpr_r3.runner import native_environment, observe_license, ready_preflight
from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase2.native import TimedMonitor, progress
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.evidence import read_closed, read_json

from . import checkpoint
from .release import POLICY, load_model, verified
from .supervisor import CoupledWindow


def grant_for(root, release, approval, verified_digest):
    from structural_approval import validate_human_record
    path = project_path(approval)
    verified_sha(path, verified_digest.upper())
    grant = read_json(path)
    identity = {"scope": release["scope"], "version": release["version"],
                "entry_sha256": sha_file(root/"batch_entry.py"), "release_sha256": sha_file(root/"OFFLINE_RELEASE.json")}
    required = {**identity, "engineering_policy_approval": POLICY, "maximum_starts": 1,
                "SOLVE_authorized": True, "resources": release["resources"], "backend": release["backend"],
                "expected_solves": release["expected_solves"]}
    require(all(grant.get(k) == value and type(grant.get(k)) is type(value) for k, value in required.items())
            and re.fullmatch(r"[A-Za-z0-9_-]{16,96}", grant.get("authorization_id", "")),
            "Grant must bind the signed Phase 4 limits, solver and real approval")
    validate_human_record(grant, identity["scope"], identity["version"], identity["entry_sha256"],
                          identity["release_sha256"])
    return grant


def run(root, release, grant, evidence):
    import io_validation as baseline
    from atomic_ack import load_case_ack_limit
    from windows_path_guard import RootLease

    caps = release["resources"]
    report = {"status": "PRELAUNCH_BLOCKED", "claim": None, "MAPDL_launch_attempts": 0, "MAPDL_launches": 0,
              "SOLVE_calls": 0, "failures": {}, "committed_steps": 0, "recovery_points": [],
              "scientific_status": "NOT_RUN", "native_completion": "NOT_PROVEN",
              "data_integrity": False, "monitor_closed": False}
    pins = {}
    try:
        baseline.joint_audit(evidence, "JOINT_PRELAUNCH_INTEGRITY.json")
        work = storage.new_run_location(release["case_id"])
        guard = storage.guard_runtime_storage(work, run_size_class=release["storage_class"], create=False)
        scratch = Path(guard.temporary_directory)
        require(str(work).isascii() and str(scratch).isascii(), "Signed native work roots must be ASCII on the workspace volume")
        work.mkdir(exist_ok=False)
        scratch.mkdir(exist_ok=False)
        report["work"] = str(work)
        evidence.write_json("STORAGE_GUARD.json", asdict(guard))
        env = native_environment(scratch, baseline.ENDPOINT)
        before = observe_license(baseline, evidence, "LICENSE_PRELAUNCH_RAW.json")
        require(before["available"] > 0, "No available MAPDL license")
        smp.preflight(caps, evidence, "SYSTEM_PRELAUNCH.json")
        case, coupler = load_model(root, release)
        rows = read_json(root/"thermal/STEP_EQUIVALENCE.json")
        for step in release["checkpoint_steps"]:
            rows[step-1]["checkpoint"] = True
        ack = root/"config/ack_case.toml"
        limit = load_case_ack_limit(ack, release["files"][str(ack)])
        contract = checkpoint.binding(coupler, thermal_input_sha256=release["model"]["payload_sha256"],
                                      dt=case.dt, code_files=release["code"])
        evidence.write_json("JOINT_CONTRACT.json", contract)
        argv = smp.argv(work, release["master"], release["backend"]["threads"])
        report["argv"] = argv
        with ExitStack() as leases:
            job = leases.enter_context(TrackedJob(caps["job_commit_bytes"]))
            monitor = TimedMonitor(job, work, scratch, evidence.directory, caps, heartbeat=caps["sample_freshness_seconds"])
            leases.callback(monitor.close)
            logs = StreamingLogs(work, caps["log_review_bytes"], release["expected_solves"])
            operator = exits = None
            try:
                monitor.start()
                evidence.write_json("RESOURCE_HANDSHAKE.json", monitor.latest)
                for path in sorted((root/"thermal").glob("*.inp")):
                    dest = work/path.name
                    with path.open("rb") as src, dest.open("xb") as dst:
                        shutil.copyfileobj(src, dst)
                    monitor.publish(dest, "SIGNED_SCIENTIFIC_INPUT", release["files"][str(path)])
                worker = leases.enter_context(ResidentReader(monitor, maximum_requests=len(release["checkpoint_steps"])+2))
                operator = CoupledWindow(case, work, rows, limit, logs, worker, release,
                                         sha_file(root/"OFFLINE_RELEASE.json"), coupler, contract)
                operator.publish_seed(monitor)
                ready = ready_preflight(worker, monitor, release["native_preflight_reference"])
                ready["official_license"] = observe_license(baseline, evidence, "LICENSE_DPF_READY_RAW.json")
                require(ready["official_license"]["available"] > 0, "No solver license with the DPF reader running")
                worker.require_alive()
                worker.preflight_passed = True
                evidence.write_json("DPF_PRELAUNCH_READY.json", {**ready, "state": "READY"})
                smp.preflight(caps, evidence, "SYSTEM_FINAL_PRELAUNCH.json")

                def occupy():
                    monitor.check()
                    worker.require_alive()
                    require(worker.preflight_passed, "DPF preflight is absent")
                    report["claim"] = smp.claim(grant, evidence, work)
                    operator.launch_claim = report["claim"]
                    evidence.write_json("NATIVE_LAUNCH_CONSUMED.json", report["claim"])
                    monitor.check()
                    monitor.launched = time.monotonic()
                    report["MAPDL_launch_attempts"] = 1

                with (work/"batch_console.raw").open("xb", buffering=0) as console:
                    with monitor.job_lock:
                        job.launch(argv, work, env, console, before_create=occupy, before_resume=worker.require_alive)
                    while True:
                        monitor.check()
                        worker.require_alive()
                        logs.live(monitor)
                        done = operator.poll(monitor)
                        code = job.exit_status(job.root.handle)
                        require(code in (None, 0) and (code is None or done), "MAPDL ended before joint completion")
                        if done and code == 0:
                            break
                        time.sleep(.025)
                terminal = work/"batch_done.flag"
                payload, pin = read_closed(terminal, work, publication=f"BATCH_JOB_DONE_{operator.last}")
                require(payload is not None, "Native terminal marker absent")
                monitor.publish(terminal, "NATIVE_BATCH_TERMINAL_MARKER", pin["sha256"], pin["identity"])
                evidence.write_json("DPF_NATURAL_SHUTDOWN.json", worker.shutdown())
                with monitor.job_lock:
                    exits = job.exits(time.monotonic()+EXIT_CONFIRM_SECONDS, check=monitor.check)
                evidence.write_json("JOB_EXIT.json", exits)
                reviewed = logs.review(monitor)
                evidence.write_json("LOG_DIAGNOSTICS.json", reviewed)
                archive = logs.archive(monitor, reviewed)["files"]
                pins.update(archive)
                evidence.write_json("RAW_LOG_ARCHIVE_INDEX.json", {"files": archive})
                report["logs"] = reviewed["status"]
                report["native_logged_solves"] = reviewed["native_completed_count"]
                require(not reviewed["hard_errors"] and reviewed["RUN_COMPLETED"]
                        and reviewed["native_completed_count"] == release["expected_solves"],
                        "Native completion or log gate failed")
                require(operator.joint.step == release["expected_solves"], "Incomplete jointly committed science")
                report["scientific_status"] = "JOINT_STEPS_COMMITTED_PENDING_FINAL_READBACK"
            except BaseException as exc:
                report["failures"]["run"] = {"detail": str(exc), "traceback": traceback.format_exc()}
                if job.active_pids():
                    job.terminate()
            finally:
                report["MAPDL_launches"] = int(job.launch_created_pid is not None)
                report["monitor_closed"] = monitor.stop_monitor()
                report["resource_fault"] = monitor.fault
                report["peak_controlled_bytes"] = monitor.peak_bytes
                if operator:
                    report["committed_steps"] = operator.joint.step
                    report["recovery_points"] = operator.recovery_points
                    report["joint_ledger"] = asdict(operator.joint.ledger)
                if report["monitor_closed"]:
                    try:
                        if exits is None and job.members:
                            exits = job.exits(time.monotonic()+EXIT_CONFIRM_SECONDS)
                            evidence.write_json("JOB_EXIT_AFTER_STOP.json", exits)
                        if report["MAPDL_launches"]:
                            observed = progress(operator, monitor, release)
                            report["progress"] = observed
                            report["SOLVE_calls"] = observed["native_solve_converged"]
                            evidence.write_json("SOLVE_PROGRESS.json", observed)
                        pins.update(monitor.verified_publications())
                        report["data_integrity"] = True
                        if report["MAPDL_launches"]:
                            expected = list(range(release["window"]["first"], release["window"]["last"]+1))
                            if (observed["native_solve_started"] == observed["native_solve_converged"] == len(expected)
                                    and observed["native_output_complete_scan"] and observed["native_run_completed_footer"]
                                    and pins.get(str(work/"batch2a.out")) == observed["native_progress_sha256"]
                                    and all(observed[key] == expected for key in
                                            ("native_exported_step_numbers", "scientifically_verified_steps", "committed_POST_steps"))):
                                report["native_completion"] = "WINDOW_COMPLETE"
                        if (report["native_completion"] == "WINDOW_COMPLETE"
                                and report["scientific_status"] == "JOINT_STEPS_COMMITTED_PENDING_FINAL_READBACK"):
                            report["scientific_status"] = "SHORT_WINDOW_JOINT_SCIENCE_VERIFIED"
                    except (OSError, ValueError, RuntimeError, KeyError) as exc:
                        report["failures"]["readback"] = str(exc)
                        report["data_integrity"] = False
                if exits:
                    after = observe_license(baseline, evidence, "LICENSE_POSTRUN_RAW.json")
                    report["licenses"] = {"before": before, "after": after}
                    report["safe_drain"] = (exits["job_drained_and_retained_processes_signalled"]
                        and exits["all_retained_exit_codes_zero"] and not exits["controlled_termination"]
                        and exits["kernel_terminated_for_limit_count"] == 0 and after["in_use"] == before["in_use"])
                    report["shutdown"] = exits["nature"]
                    report["all_kernel_member_exit_codes_proven"] = exits["all_kernel_member_exit_codes_proven"]
        baseline.joint_audit(evidence, "JOINT_POSTRUN_INTEGRITY.json")
    except BaseException as exc:
        report["failures"]["guard"] = {"detail": str(exc), "traceback": traceback.format_exc()}
    if report["claim"]:
        report["status"] = "FAIL_OR_BLOCKED"
        if (not report["failures"] and report["scientific_status"] == "SHORT_WINDOW_JOINT_SCIENCE_VERIFIED"
                and report["SOLVE_calls"] == release["expected_solves"]
                and report["data_integrity"] and report["monitor_closed"] and not report["resource_fault"]
                and report.get("safe_drain")):
            report["status"] = ("NATIVE_WINDOW_VERIFIED" if report["all_kernel_member_exit_codes_proven"]
                                and report["logs"] == "CLEAN_CLASSIFIED_LOGS" else "INDEPENDENT_DOMAIN_REVIEW_REQUIRED")
    evidence.write_json("BATCH_NATIVE_RECEIPT.json", report)
    for folder in (evidence.directory, Path(report["work"]) if "work" in report else None):
        if folder is not None and folder.is_dir():
            with closing(RootLease(folder)) as lease:
                for path in folder.iterdir():
                    if path.is_file() and (folder == evidence.directory or StreamingLogs.raw_log(path.name)):
                        lease.check(path)
                        if str(path) not in pins:
                            pins[str(path)] = sha_file(path)
    evidence.write_json("NATIVE_EVIDENCE_SHA256_INDEX.json", {"files": pins, "status": report["status"]})
    return report


def entry(root, options=None):
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--native-coupled", action="store_true")
    cli.add_argument("--approval-file")
    cli.add_argument("--approval-sha256")
    cli.add_argument("--evidence-root")
    args = cli.parse_args(options)
    root = project_path(root)
    smp.configure(root)
    release = verified(root)
    if args.plan:
        result = read_json(root/"SINGLE_RUN_REQUEST.json")
        require(result["request_only"] is True and result["authorized"] is False
                and result["standalone_approval_json"] == {
                    "decision": "APPROVE_SINGLE_START", "scope": release["scope"], "version": release["version"],
                    "entry_sha256": sha_file(root/"batch_entry.py"), "release_sha256": sha_file(root/"OFFLINE_RELEASE.json")},
                "The displayed native request differs from the verified release")
    else:
        require(args.approval_file and args.approval_sha256 and args.evidence_root, "Real single-run approval is required")
        approved = grant_for(root, release, args.approval_file, args.approval_sha256)
        with smp.launch_lock():
            result = run(root, release, approved, smp.Evidence(project_path(args.evidence_root)))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if args.plan or result["status"] == "NATIVE_WINDOW_VERIFIED" else 2
