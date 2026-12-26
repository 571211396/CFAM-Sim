"""Authorized small Batch-SMP structural validation, using the production safeguards."""

import argparse
from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys
import time
import traceback

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_bpr_r2.logs import StreamingLogs
from ansys_simulation_agent.apdl_bpr_r3.job_exit import EXIT_CONFIRM_SECONDS, TrackedJob
from ansys_simulation_agent.apdl_bpr_r3.progress import native_counts, post_ack_steps
from ansys_simulation_agent.apdl_bpr_r3.runner import native_environment, observe_license
from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase2.native import TimedMonitor
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.evidence import read_closed, read_json, write_json
from .native import ACK_MARKER, TOLERANCE, audit_commands, compare_apdl, decode_inputs


STATUS = "OFFLINE_PREPARED_PHASE5_STRUCTURAL_PROBE_NATIVE_VALIDATION_PENDING"
LIMITS = {"wall_seconds":300, "working_bytes":1024**3, "owned_rss_bytes":2*1024**3,
          "startup_ram_bytes":8*1024**3, "startup_disk_bytes":8*1024**3, "job_commit_bytes":8*1024**3,
          "sample_freshness_seconds":8, "gate_seconds":30, "log_review_bytes":64*1024**2,
          "job_exit_confirm_seconds":EXIT_CONFIRM_SECONDS}
BACKEND = {"name":"ANSYS_BATCH_SMP","threads":1}


def approval(root, release):
    return {"decision":"APPROVE_SINGLE_START", "scope":release["scope"], "version":release["version"],
            "entry_sha256":sha_file(root/"batch_entry.py"), "release_sha256":sha_file(root/"OFFLINE_RELEASE.json")}


def verify(root):
    data = read_json(root/"OFFLINE_RELEASE.json")
    require(root.parent == smp.CANDIDATES and data["status"] == STATUS and data["engineering_policy"] == smp.POLICY
            and data["backend"] == BACKEND and data["resources"] == LIMITS and data["expected_solves"] == 3
            and data["MAPDL_launches"] == data["SOLVE_calls"] == 0 and data["tolerances"] == TOLERANCE
            and data["python"] == str(Path(sys.executable).resolve()), "Structural candidate or Python contract changed")
    for path, pin in data["files"].items():
        verified_sha(path,pin)
    decks = root/"structural"
    signed = {Path(name) for name in data["files"] if Path(name).parent == decks}
    require(signed == set(decks.glob("*.inp")), "Structural input set differs from release")
    models = [decks/f"hmdl{i:03}.inp" for i in range(1,4)]
    require(signed == {decks/data["master"],*models}, "Unexpected APDL filename")
    audit_commands((decks/data["master"]).read_text(encoding="ascii").splitlines(),
                   [p.read_text(encoding="ascii").splitlines() for p in models])
    return data


def publish_marker(monitor, name, expected):
    path = monitor.work/name
    raw, pin = read_closed(path, monitor.work, publication=expected)
    if raw is not None:
        return monitor.publish(path,"NATIVE_STRUCTURAL_GATE",pin["sha256"],pin["identity"])
    return None


def wait_marker(monitor, job, logs, name, value, *, seconds):
    stop = time.monotonic()+seconds
    identity = None
    while time.monotonic() < stop:
        monitor.check()
        logs.live(monitor)
        path = monitor.work/name
        if path.exists():
            raw, pin = read_closed(path,monitor.work,publication=value)
            require(identity in (None,pin["identity"]), f"Native gate file identity changed: {name}")
            identity = pin["identity"]
            if raw is not None:
                return monitor.publish(path,"NATIVE_STRUCTURAL_GATE",pin["sha256"],pin["identity"])
        else:
            require(identity is None, f"Native gate file disappeared: {name}")
        require(job.exit_status(job.root.handle) is None, f"MAPDL exited before {value}")
        time.sleep(.025)
    raise RuntimeError(f"Native structural stage deadline: {value}")


def run(root, release, grant, evidence):
    import io_validation as baseline
    from atomic_ack import load_case_ack_limit, publish_ack
    from windows_path_guard import RootLease

    result = {"status":"PRELAUNCH_BLOCKED", "MAPDL_launch_attempts":0, "MAPDL_launches":0, "claim":None,
              "SOLVE_calls":0, "stages_POST_committed":[], "data_integrity":False, "failures":{}}
    caps = release["resources"]
    pins = {}
    work = None
    try:
        baseline.joint_audit(evidence,"JOINT_PRELAUNCH_INTEGRITY.json")
        work = storage.new_run_location(release["case_id"])
        guard = storage.guard_runtime_storage(work,run_size_class="smoke",create=False)
        scratch = Path(guard.temporary_directory)
        require(str(work).isascii() and str(scratch).isascii(), "Use ASCII isolated local runtime roots")
        work.mkdir(exist_ok=False)
        scratch.mkdir(exist_ok=False)
        result["work"] = str(work)
        evidence.write_json("STORAGE_GUARD.json",asdict(guard))
        before=observe_license(baseline,evidence,"LICENSE_PRELAUNCH_RAW.json")
        require(before["available"] > 0,"No available licenced MAPDL seat")
        env = native_environment(scratch,baseline.ENDPOINT)
        ack = root/"config/ack_case.toml"
        cap = load_case_ack_limit(ack,release["files"][str(ack)])
        mesh, rows, reference = decode_inputs(root)
        argv = smp.argv(work,release["master"],release["backend"]["threads"])
        result["argv"] = argv
        with TrackedJob(caps["job_commit_bytes"]) as job:
            monitor = TimedMonitor(job,work,scratch,evidence.directory,caps,heartbeat=caps["sample_freshness_seconds"])
            logs = StreamingLogs(work,caps["log_review_bytes"],release["expected_solves"])
            exits = None
            try:
                monitor.start()
                evidence.write_json("RESOURCE_HANDSHAKE.json",monitor.latest)
                for source in sorted((root/"structural").glob("*.inp")):
                    target = work/source.name
                    with source.open("rb") as src, target.open("xb") as dst:
                        shutil.copyfileobj(src,dst)
                    monitor.publish(target,"SIGNED_STRUCTURAL_INPUT",release["files"][str(source)])
                smp.preflight(caps,evidence,"SYSTEM_FINAL_PRELAUNCH.json")

                def occupy():
                    monitor.check()
                    result["claim"] = smp.claim(grant,evidence,work)
                    evidence.write_json("NATIVE_LAUNCH_CONSUMED.json",result["claim"])
                    monitor.check()
                    monitor.launched = time.monotonic()
                    result["MAPDL_launch_attempts"] = 1

                with (work/"batch_console.raw").open("xb",buffering=0) as console:
                    with monitor.job_lock:
                        job.launch(argv,work,env,console,before_create=occupy,before_resume=monitor.check)
                    for i,row in enumerate(rows,1):
                        tag=f"{i:03}"
                        wait_marker(monitor,job,logs,f"hpre{tag}.flag",f"HPRE{tag}",seconds=caps["gate_seconds"])
                        publish_ack(work,i,"PRE",monitor,case_limit=cap)
                        wait_marker(monitor,job,logs,f"hpost{tag}.flag",f"HPOST{tag}",seconds=caps["gate_seconds"])
                        path=work/f"hs{tag}.txt"
                        raw, proof=read_closed(path,work)
                        export=monitor.publish(path,"NATIVE_STRUCTURAL_FIELD_EXPORT",proof["sha256"],proof["identity"])
                        _, scientific=compare_apdl(raw,mesh,row,reference,i)
                        retained={ext:monitor.publish(work/f"hist{tag}.{ext}","NATIVE_STRUCTURAL_"+ext.upper())
                                  for ext in ("db","rst")}
                        file=work/f"structural_stage{tag}.json"
                        audit={**row,"errors":scientific,"limits":TOLERANCE,"export":export,"native":retained}
                        write_json(file,audit)
                        monitor.publish(file,"STRUCTURAL_RESULT_SET_AND_PREDECLARED_COMPARISONS")
                        publish_ack(work,i,"POST",monitor,case_limit=cap)
                        result["stages_POST_committed"].append(i)
                    while True:
                        monitor.check()
                        logs.live(monitor)
                        code=job.exit_status(job.root.handle)
                        require(code in (0,None),"Unexpected MAPDL root exit")
                        if code == 0:
                            break
                        time.sleep(.025)
                require(publish_marker(monitor,"batch_done.flag",ACK_MARKER), "Native terminal marker missing")
                with monitor.job_lock:
                    exits=job.exits(time.monotonic()+EXIT_CONFIRM_SECONDS,check=monitor.check)
                evidence.write_json("JOB_EXIT.json",exits)
                review=logs.review(monitor)
                evidence.write_json("LOG_DIAGNOSTICS.json",review)
                pins.update(logs.archive(monitor,review)["files"])
                result["logs"]=review["status"]
            except BaseException as exc:
                result["failures"]["runtime"]={"error":str(exc),"traceback":traceback.format_exc()}
                if job.active_pids():
                    job.terminate()
            finally:
                result["MAPDL_launches"] = int(job.launch_created_pid is not None)
                result["monitor_closed"] = monitor.stop_monitor()
                result["monitor_fault"] = monitor.fault
                result["peak_controlled_bytes"] = monitor.peak_bytes
                try:
                    if exits is None and job.members:
                        exits=job.exits(time.monotonic()+EXIT_CONFIRM_SECONDS)
                        evidence.write_json("JOB_EXIT_AFTER_STOP.json",exits)
                    if result["MAPDL_launches"]:
                        counts=native_counts(work/"batch2a.out",caps["log_review_bytes"],lease=monitor.boundary,
                                             work_limit=caps["working_bytes"])
                        result["SOLVE_calls"]=counts["native_solve_converged"]
                        acked, error=post_ack_steps(evidence.directory/"LIFECYCLE.jsonl")
                        result.update(progress=counts, actual_POST_ACK=acked, ack_evidence_error=error)
                    if result["monitor_closed"]:
                        pins.update(monitor.verified_publications())
                        result["data_integrity"]=True
                finally:
                    monitor.close()
            if exits:
                after=observe_license(baseline,evidence,"LICENSE_POSTRUN_RAW.json")
                result["safe_drain"]=(exits["job_drained_and_retained_processes_signalled"]
                    and exits["all_retained_exit_codes_zero"] and not exits["controlled_termination"]
                    and exits["kernel_terminated_for_limit_count"] == 0 and after["in_use"] == before["in_use"])
                result["all_kernel_member_exit_codes_proven"]=exits["all_kernel_member_exit_codes_proven"]
                result["licenses"]={"before":before,"after":after}
        baseline.joint_audit(evidence,"JOINT_POSTRUN_INTEGRITY.json")
    except BaseException as exc:
        result["failures"]["guard"]={"error":str(exc),"traceback":traceback.format_exc()}
    progress = result.get("progress",{})
    full=([1,2,3] == result.get("actual_POST_ACK") == result["stages_POST_committed"]
          and result["SOLVE_calls"] == progress.get("native_solve_started") == release["expected_solves"]
          and progress.get("native_output_complete_scan") and progress.get("native_run_completed_footer")
          and progress.get("native_progress_sha256") == pins.get(str(work/"batch2a.out") if work else "")
          and not result.get("ack_evidence_error") and result["data_integrity"])
    result["science"] = "APDL_EXPORTS_VERIFIED_INDEPENDENT_RST_READBACK_PENDING" if full else "INCOMPLETE"
    if result["claim"]:
        result["status"] = "FAIL_OR_BLOCKED"
        if full and not result["failures"] and result.get("safe_drain") and not result.get("monitor_fault"):
            result["status"]=("NATIVE_WINDOW_VERIFIED_PENDING_RST_AUDIT"
                              if result.get("all_kernel_member_exit_codes_proven")
                              and result.get("logs") == "CLEAN_CLASSIFIED_LOGS" else "INDEPENDENT_DOMAIN_REVIEW_REQUIRED")
    evidence.write_json("BATCH_NATIVE_RECEIPT.json",result)
    for folder in (evidence.directory,work):
        if folder is not None and folder.is_dir():
            with closing(RootLease(folder)) as lease:
                for path in folder.iterdir():
                    if path.is_file() and (folder == evidence.directory or StreamingLogs.raw_log(path.name)):
                        lease.check(path)
                        pins[str(path)]=sha_file(path)
    evidence.write_json("NATIVE_EVIDENCE_SHA256_INDEX.json",{"files":pins,"status":result["status"]})
    return result


def entry(root, options=None):
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan",action="store_true")
    mode.add_argument("--native-structure",action="store_true")
    p.add_argument("--approval-file")
    p.add_argument("--approval-sha256")
    p.add_argument("--evidence-root")
    args=p.parse_args(options)
    root=project_path(root)
    smp.configure(root)
    release=verify(root)
    if args.plan:
        result=read_json(root/"SINGLE_RUN_REQUEST.json")
        require(result["request_only"] is True and result["authorized"] is False
                and result["standalone_approval_json"] == approval(root,release),"Request does not match signed release")
    else:
        require(args.evidence_root,"A fresh structural native evidence directory is required")
        grant=smp.approved_grant(root,release,args.approval_file,args.approval_sha256)
        with smp.launch_lock():
            result=run(root,release,grant,smp.Evidence(project_path(args.evidence_root)))
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    return 0 if args.plan or result["status"] != "FAIL_OR_BLOCKED" and result["claim"] else 2
