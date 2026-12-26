
from contextlib import ExitStack, closing
from dataclasses import asdict
from pathlib import Path
import shutil
import time
import traceback
from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_bpr_r2.logs import StreamingLogs
from ansys_simulation_agent.apdl_bpr_r3.job_exit import EXIT_CONFIRM_SECONDS
from ansys_simulation_agent.apdl_bpr_r3.progress import native_counts, post_ack_steps
from ansys_simulation_agent.apdl_bpr_r3.runner import native_environment, observe_license
from ansys_simulation_agent.apdl_platform_phase2.native import TimedMonitor
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file
from ansys_simulation_agent.apdl_platform_phase5.native import ACK_MARKER, TOLERANCE, decode_inputs
from ansys_simulation_agent.apdl_platform_phase5.runner import publish_marker, wait_marker
from ansys_simulation_agent.apdl_platform_phase6.native_structure import compare_stage
from ansys_simulation_agent.apdl_platform_phase5_followup.native_suite import (
    live_preflight, reader_binding,
)
from ansys_simulation_agent.apdl_platform_phase5_followup.coordinate_release import prepare_worker
from ansys_simulation_agent.apdl_platform_production.production_closeout import ProductionJob, close_native_job
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.evidence import read_closed, write_json

def run(root, release, grant, evidence):
    import io_validation as baseline
    from atomic_ack import load_case_ack_limit, publish_ack
    from windows_path_guard import RootLease

    result = {"status":"PRELAUNCH_BLOCKED", "MAPDL_launch_attempts":0, "MAPDL_launches":0, "claim":None,
              "SOLVE_calls":0, "stages_POST_committed":[], "data_integrity":False, "failures":{}}
    caps = release["resources"]
    result["closeout_policy"] = release["closeout_policy"]["name"]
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
        with ProductionJob(caps["job_commit_bytes"]) as job, ExitStack() as readers:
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
                live_preflight(caps,evidence,"SYSTEM_BEFORE_DPF.json",release)
                worker, inputs = prepare_worker(root, monitor, release, readers, evidence)
                live_preflight(caps,evidence,"SYSTEM_FINAL_PRELAUNCH.json",release)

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
                        deadline = time.monotonic()+caps["gate_seconds"]
                        _, scientific=compare_stage(raw,mesh,row,reference,i)
                        retained={ext:monitor.publish(work/f"hist{tag}.{ext}","NATIVE_STRUCTURAL_"+ext.upper())
                                  for ext in ("db","rst")}
                        sources = {name: inputs[name] for name in ("plan","reference")}
                        sources["export"] = reader_binding(path,export)
                        sources.update({ext:reader_binding(work/f"hist{tag}.{ext}",pin)
                                        for ext,pin in retained.items()})
                        if release["case"] == "restore":
                            sources["continuous"] = inputs[f"continu{tag}.rst"]
                        dpf = worker.check_stage(i,sources,deadline)
                        monitor.check()
                        require(time.monotonic() < deadline,"Structural result publication deadline exceeded")
                        file=work/f"structural_stage{tag}.json"
                        audit={**row,"errors":scientific,"limits":release["science_thresholds"],"export":export,"native":retained,"DPF":dpf}
                        write_json(file,audit)
                        monitor.publish(file,"STRUCTURAL_RESULT_SET_AND_PREDECLARED_COMPARISONS")
                        publish_ack(work,i,"POST",monitor,case_limit=cap)
                        result["stages_POST_committed"].append(i)
                    wait_marker(monitor,job,logs,"batch_done.flag",ACK_MARKER,seconds=caps["gate_seconds"])
                exits=close_native_job(job,worker,monitor,evidence,caps,result["failures"])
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
                        exits["notifications"] = job.notifications()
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
    full=(list(range(1,release["expected_solves"]+1)) == result.get("actual_POST_ACK") == result["stages_POST_committed"]
          and result["SOLVE_calls"] == progress.get("native_solve_started") == release["expected_solves"]
          and progress.get("native_output_complete_scan") and progress.get("native_run_completed_footer")
          and progress.get("native_progress_sha256") == pins.get(str(work/"batch2a.out") if work else "")
          and not result.get("ack_evidence_error") and result["data_integrity"])
    result["science"] = "NATIVE_STRUCTURE_AND_INDEPENDENT_RST_VERIFIED" if full else "INCOMPLETE"
    if result["claim"]:
        result["status"] = "FAIL_OR_BLOCKED"
        if full and not result["failures"] and result.get("safe_drain") and not result.get("monitor_fault"):
            result["status"]=("NATIVE_STRUCTURE_AND_CLOSEOUT_VERIFIED"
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
