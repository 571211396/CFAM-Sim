"""Release and run new structural probes with the shared production closeout."""

import argparse
import importlib.util
import inspect
import json
from pathlib import Path
import re
import shutil
import sys
import time

import psutil

from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase5 import runner as original
from ansys_simulation_agent.apdl_platform_phase5.native import audit_commands
from ansys_simulation_agent.apdl_platform_production import production_closeout as closing
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.evidence import read_json
from .structural_dpf import StructuralReader


STATUS = "OFFLINE_PREPARED_PHASE5_REMAINING_NATIVE_VALIDATION_PENDING"
SOURCE_POLICY = "FROZEN_R2_SCIENCE_REFERENCE_WITH_FRESH_EXCLUSIVITY_V1"
CAPS = original.LIMITS | {"job_exit_confirm_seconds": closing.LICENSE_EXIT_SECONDS}
CASE_COUNTS = {"restore":2,"spatial":1,"process":3}
COMPARISONS = {"restore":"R2_ELASTIC_RECONSTRUCTION","spatial":"SUBCELL_MIDPOINT","process":"LAMINATE"}
ENGINE = "signed_structure_engine.py"


def policy():
    return {
        "name": closing.POLICY,
        "core_exit_s": closing.EXIT_CONFIRM_SECONDS,
        "verified_official_license_client_exit_s": closing.LICENSE_EXIT_SECONDS,
        "dpf_required_before_POST": True,
        "real_resource_sample_freshness_s": CAPS["sample_freshness_seconds"],
        "require_known_kernel_member_exit_codes": True,
    }


def live_preflight(caps, evidence, label, release):
    from ansys_simulation_agent.apdl_platform_smp.job import bind_api, process_snapshot

    smp.preflight(caps,evidence,label)
    require(not any(name.casefold()=="ansys.exe" for _,_,name in process_snapshot(bind_api())),
            "A separate ANSYS solver is still active")
    if release["case"] == "restore":
        member = release["r2_unproven_historical_member"]
        prior_created = (member["creation_FILETIME"]-116444736000000000)/1e7
        try:
            found = psutil.Process(member["pid"])
            different = abs(found.create_time()-prior_created) > .001
            require(different, "The retained historical license process still exists")
            state = "PID_REUSED"
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            state = "PID_ABSENT"
        # AccessDenied is intentionally not treated as current proof.
        evidence.write_json("R2_HISTORICAL_PID_"+label,{
            "pid":member["pid"],"source_creation_FILETIME":member["creation_FILETIME"],
            "current_identity_check":state,"historical_exit_code":None,"historical_job_drain":"NOT_PROVEN",
        })


def prepare_worker(root, monitor, release, stack, evidence):
    names = ["STRUCTURAL_PROBE_PLAN.json","REFERENCE.npz"]
    if release["case"] == "restore":
        names.extend(f"continu{i:03}.rst" for i in range(1, release["expected_solves"]+1))
    bindings = {}
    for name in names:
        source, target = root/name, monitor.work/name
        with source.open("rb") as original_file, target.open("xb") as copy:
            shutil.copyfileobj(original_file,copy)
        pin = monitor.publish(target, "SIGNED_STRUCTURAL_READER_INPUT", release["files"][str(source)])
        role = {"STRUCTURAL_PROBE_PLAN.json":"plan","REFERENCE.npz":"reference"}.get(name,name)
        bindings[role] = reader_binding(target,pin)
    worker = stack.enter_context(StructuralReader(monitor,release["expected_solves"]))
    evidence.write_json("DPF_STRUCTURAL_READY.json",worker.start())
    return worker, bindings


def reader_binding(path, pin):
    return {"name":path.name, "identity":list(pin["identity"]), "bytes":pin["bytes"], "sha256":pin["sha256"]}


ENGINE_IMPORTS = '''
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
from ansys_simulation_agent.apdl_platform_phase5_followup.native_checks import compare_stage
from ansys_simulation_agent.apdl_platform_phase5_followup.native_suite import (
    live_preflight, prepare_worker, reader_binding,
)
from ansys_simulation_agent.apdl_platform_production.production_closeout import ProductionJob, close_native_job
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.evidence import read_closed, write_json

'''


def engine_bytes(original_sha256):
    """Reuse the frozen loop, with explicitly bounded substitutions as in production."""
    verified_sha(original.__file__,original_sha256)
    code = inspect.getsource(original.run)
    patches = (
        ('    caps = release["resources"]',
         '    caps = release["resources"]\n    result["closeout_policy"] = release["closeout_policy"]["name"]'),
        ('        with TrackedJob(caps["job_commit_bytes"]) as job:',
         '        with ProductionJob(caps["job_commit_bytes"]) as job, ExitStack() as readers:'),
        ('                smp.preflight(caps,evidence,"SYSTEM_FINAL_PRELAUNCH.json")',
         '''                live_preflight(caps,evidence,"SYSTEM_BEFORE_DPF.json",release)
                worker, inputs = prepare_worker(root, monitor, release, readers, evidence)
                live_preflight(caps,evidence,"SYSTEM_FINAL_PRELAUNCH.json",release)'''),
        ('                        _, scientific=compare_apdl(raw,mesh,row,reference,i)',
         '''                        deadline = time.monotonic()+caps["gate_seconds"]
                        _, scientific=compare_stage(raw,mesh,row,reference,i)'''),
        ('                        file=work/f"structural_stage{tag}.json"',
         '''                        sources = {name: inputs[name] for name in ("plan","reference")}
                        sources["export"] = reader_binding(path,export)
                        sources.update({ext:reader_binding(work/f"hist{tag}.{ext}",pin)
                                        for ext,pin in retained.items()})
                        if release["case"] == "restore":
                            sources["continuous"] = inputs[f"continu{tag}.rst"]
                        dpf = worker.check_stage(i,sources,deadline)
                        monitor.check()
                        require(time.monotonic() < deadline,"Structural result publication deadline exceeded")
                        file=work/f"structural_stage{tag}.json"'''),
        ('audit={**row,"errors":scientific,"limits":TOLERANCE,"export":export,"native":retained}',
         'audit={**row,"errors":scientific,"limits":release["science_thresholds"],"export":export,"native":retained,"DPF":dpf}'),
        ('''                    while True:
                        monitor.check()
                        logs.live(monitor)
                        code=job.exit_status(job.root.handle)
                        require(code in (0,None),"Unexpected MAPDL root exit")
                        if code == 0:
                            break
                        time.sleep(.025)
                require(publish_marker(monitor,"batch_done.flag",ACK_MARKER), "Native terminal marker missing")''',
         '''                    wait_marker(monitor,job,logs,"batch_done.flag",ACK_MARKER,seconds=caps["gate_seconds"])'''),
        ('''                with monitor.job_lock:
                    exits=job.exits(time.monotonic()+EXIT_CONFIRM_SECONDS,check=monitor.check)''',
         '''                exits=close_native_job(job,worker,monitor,evidence,caps,result["failures"])'''),
        ('''                        evidence.write_json("JOB_EXIT_AFTER_STOP.json",exits)''',
         '''                        exits["notifications"] = job.notifications()
                        evidence.write_json("JOB_EXIT_AFTER_STOP.json",exits)'''),
        ('[1,2,3] == result.get("actual_POST_ACK")',
         'list(range(1,release["expected_solves"]+1)) == result.get("actual_POST_ACK")'),
        ('APDL_EXPORTS_VERIFIED_INDEPENDENT_RST_READBACK_PENDING','NATIVE_STRUCTURE_AND_INDEPENDENT_RST_VERIFIED'),
        ('NATIVE_WINDOW_VERIFIED_PENDING_RST_AUDIT','NATIVE_STRUCTURE_AND_CLOSEOUT_VERIFIED'),
    )
    for old,new in patches:
        require(code.count(old) == 1, "The frozen structural run loop no longer has the expected shape")
        code = code.replace(old,new,1)
    source = ENGINE_IMPORTS + code
    compile(source,ENGINE,"exec")
    return source.encode("utf-8")


def verify(root):
    release = read_json(root/"OFFLINE_RELEASE.json")
    kind = release["case"]
    stages = CASE_COUNTS.get(kind)
    require(root.parent == smp.CANDIDATES and root.name.isascii()
            and stages is not None and release["expected_solves"] == stages
            and release["status"] == STATUS and release["engineering_policy"] == smp.POLICY
            and release["closeout_policy"] == policy()
            and release["backend"] == original.BACKEND and release["resources"] == CAPS
            and release["python"] == str(Path(sys.executable).resolve())
            and release["MAPDL_launches"] == release["SOLVE_calls"] == 0
            and release["source_acceptance_policy"] == (SOURCE_POLICY if kind=="restore" else "FROZEN_OFFLINE_REFERENCE"),
            "Structural successor release policies, scope or execution limits differ")
    require(re.fullmatch(r"APDL_PHASE5_[A-Z0-9_]+_SINGLE_RUN",release["scope"]) is not None,
            "A distinct structural single-start scope is required")
    pins = release["files"]
    for path,digest in pins.items():
        verified_sha(path,digest)
    require((root/ENGINE).read_bytes() == engine_bytes(pins[str(Path(original.__file__).resolve())]),
            "The packaged execution loop differs from its signed substitutions")
    decks = root/"structural"
    master = decks/"structural_batch.inp"
    models = [decks/f"hmdl{i:03}.inp" for i in range(1,stages+1)]
    require(release["master"] == master.name
            and {Path(name) for name in pins if Path(name).parent==decks} == {master,*models}
            and set(decks.glob("*.inp")) == {master,*models},"The structural decks were not exactly released")
    lines = master.read_text("ascii").splitlines()
    require(lines[-1:]==["/EXIT,NOSAVE"],"The native master requires a normal no-save exit")
    audit_commands(lines,[path.read_text("ascii").splitlines() for path in models])
    mesh, plan, _ = original.decode_inputs(root)
    require(len(plan)==stages and len({s["event_id"] for s in plan})==stages
            and all(row["native_stage"]==i and row["comparison"]==COMPARISONS[kind]
                    and len(row["active"])==len(mesh.element_ids) for i,row in enumerate(plan,1)),
            "Invalid signed physical event or active structural mesh")
    if kind=="restore":
        require([s["role"] for s in plan]==["BEFORE_RELEASE","AFTER_RELEASE"]
                and all(s["physical_time_s"]=="1/10" for s in plan)
                and plan[0]["fixed"]!=plan[1]["fixed"]
                and all(str(root/f"continu{i:03}.rst") in pins for i in range(1,stages+1)),
                "Recovered source or equal-clock constraint events differ")
    return release


def request(root, release):
    keys = ("case","closeout_policy","source_acceptance_policy","resources","backend","expected_solves","science_thresholds")
    return {**{key:release[key] for key in keys},"requested_starts":1,"request_only":True,"authorized":False,
            "entry":str(root/"batch_entry.py"),"release":str(root/"OFFLINE_RELEASE.json"),
            "scientific_study":read_json(root/"STRUCTURAL_PROBE_PLAN.json")["study"],
            "standalone_approval_json":original.approval(root,release)}


def entry(root):
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan",action="store_true")
    mode.add_argument("--native-structure",action="store_true")
    parser.add_argument("--approval-file")
    parser.add_argument("--approval-sha256")
    parser.add_argument("--evidence-root")
    args=parser.parse_args()
    root=project_path(root)
    smp.configure(root)
    release=verify(root)
    if args.plan:
        report=request(root,release)
        require(report==read_json(root/"SINGLE_RUN_REQUEST.json"),"The submitted approval object differs from the actual release")
    else:
        grant=smp.approved_grant(root,release,args.approval_file,args.approval_sha256)
        require(grant.get("production_closeout_policy")==closing.POLICY
                and grant.get("source_acceptance_policy")==release["source_acceptance_policy"],
                "The formal grant does not include both signed successor policies")
        require(args.evidence_root,"A fresh evidence root is required")
        spec=importlib.util.spec_from_file_location("signed_phase5_structure_engine",root/ENGINE)
        engine=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(engine)
        with smp.launch_lock():
            report=engine.run(root,release,grant,smp.Evidence(project_path(args.evidence_root)))
    print(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False))
    return 0 if args.plan or report["status"]=="NATIVE_STRUCTURE_AND_CLOSEOUT_VERIFIED" else 2
