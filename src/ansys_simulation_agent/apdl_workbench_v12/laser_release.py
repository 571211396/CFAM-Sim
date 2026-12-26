"""Signed small-model thermal verification with the existing Workbench SMP kernel."""

import argparse
import importlib.util
from pathlib import Path
import shutil
import sys
from uuid import uuid4

import numpy as np

from ansys_simulation_agent.apdl_platform.paths import PROJECT, project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase6 import native_model, native_release
from ansys_simulation_agent.apdl_platform_production import production_closeout
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.surface import save_lines
from ansys_simulation_agent.apdl_workbench import native, project

from . import model


STATUS = "OFFLINE_PREPARED_WORKBENCH_V12_NOZZLE_LASER_NATIVE_PENDING"
ENTRY = native.ENTRY.replace("apdl_workbench.native", "apdl_workbench_v12.laser_release")
MODEL = native.MODEL


def candidate_model(doc, directory):
    require(doc["case_class"]=="validation" and doc["mode"] in {"TRANSIENT_THERMAL","DEPOSITION_THERMAL"}
            and "laser_system" in doc and "device_provenance" not in doc
            and not doc.get("geometry_review",{}).get("unresolved"),
            "The initial nozzle-source verification release is for independent small pure-thermal validation projects")
    _, compiled, _, _, _ = model.compile_document(doc,directory,"SMALL_REFERENCE")
    require(compiled is not None and compiled.steps <= 64, "Use a short independent native validation of no more than 64 steps")
    return compiled


def load_model(root,release):
    compiled = candidate_model(project.read_project(root/MODEL),root)
    file = root/"PROCESS_INPUT.json"
    pin = verified_sha(file,release["model"]["payload_sha256"])
    require(project.encoded(compiled.inputs())==file.read_bytes() and compiled.steps==release["expected_solves"]
            and compiled.definition.fingerprint()==release["model"]["mesh_sha256"]
            and compiled.resources==release["resources"] and compiled.backend==release["backend"]
            and list(compiled.checkpoints)==release["checkpoint_steps"], "The immutable nozzle-source inputs did not reproduce")
    return compiled,compiled.coupler(pin)


def read_reference(root):
    return native.read_reference(root)


WORKER = native.WORKER


def follows(candidate):
    p = Path(candidate)
    return (p.name.startswith("wb12_laser_") and (p/"OFFLINE_RELEASE.json").is_file()
            and project.load_json(p/"OFFLINE_RELEASE.json").get("status")==STATUS)


def verify(root):
    root = project_path(root)
    release = project.load_json(root/"OFFLINE_RELEASE.json")
    require(root.parent==smp.CANDIDATES and follows(root) and root.name==release["case_id"]
            and release["process_policy"]==native.POLICY and release["engineering_policy"]==smp.POLICY
            and release["closeout_policy"]==production_closeout.POLICY and release["science_limits"]==native_model.LIMITS
            and release["MAPDL_launches"]==release["SOLVE_calls"]==0, "Unexpected nozzle-source release or policy")
    require((root/"thermal/run.inp").is_file(), "历史测试候选已退役，请重新编译和发布")
    for name,digest in release["files"].items():
        verified_sha(Path(name),digest)
    covered = {Path(name) for name in release["files"] if Path(name).is_relative_to(root)}
    require(covered|{root/"OFFLINE_RELEASE.json",root/"SINGLE_RUN_REQUEST.json"}==
            {p for p in root.rglob("*") if p.is_file()}, "Unexpected nozzle-source release inventory")
    request = project.load_json(root/"SINGLE_RUN_REQUEST.json")
    require(request["standalone_approval_json"]==native_release.approval(root,release), "Nozzle-source approval object changed")
    load_model(root,release)
    return release


def publish(path):
    from ansys_simulation_agent.apdl_workbench_v13 import runtime_inputs

    path = Path(path).resolve(strict=True)
    compiled = candidate_model(project.read_project(path),path.parent)
    document = native.snapshot(compiled)
    source_kernel, baseline = native.kernel()
    local = Path(__file__).resolve().parent
    parts = ("__init__.py","beam_projection.py","beams.py","model.py","robot.py","sparse_heat.py","laser_release.py")
    code = baseline["code"] | native.reference_code() | {(local/n).relative_to(PROJECT).as_posix():sha_file(local/n) for n in parts}
    policy = Path(runtime_inputs.__file__)
    code[policy.relative_to(PROJECT).as_posix()] = sha_file(policy)
    version = project.identity({"project":document,"code":code})[:12].lower()
    case_id = f"wb12_laser_{document['project_id']}_{version}"
    root = smp.CANDIDATES/case_id
    if root.exists():
        verify(root)
        return root
    stage = smp.CANDIDATES/f".wb12_laser_stage_{uuid4().hex}"
    stage.mkdir()
    try:
        (stage/"atomic_ack.py").write_bytes((source_kernel/"atomic_ack.py").read_bytes())
        (stage/"config").mkdir()
        (stage/"config/ack_case.toml").write_text(f"[numerical]\nmax_steps = {compiled.steps}\n",encoding="ascii")
        project.write_exclusive(stage/MODEL,document)
        process_file = stage/"PROCESS_INPUT.json"
        process = compiled.inputs()
        project.write_exclusive(process_file,process)
        process_pin = sha_file(process_file)
        target = stage/"thermal"
        target.mkdir()
        for name,lines in native_release.thermal_decks(compiled).items():
            save_lines(target/name,lines)
        project.write_exclusive(target/"STEP_EQUIVALENCE.json",compiled.rows())
        project.write_exclusive(stage/"NOZZLE_AND_BEAM_LEDGER.json",[f.source_audit for f in compiled.process.intervals])
        mesh = stage/"NATIVE_MESH.json"
        project.write_exclusive(mesh,{k:process["process"][k] for k in ("nodes","connectivity_1_based","mesh_sha256")})
        scripts = native.generated_scripts(source_kernel,baseline,sha_file(mesh))
        scripts["batch_entry.py"] = ENTRY
        name = native_release.ENGINE
        scripts[name] = native_release.substitute(scripts[name], ((
            "from ansys_simulation_agent.apdl_workbench.native import load_model, read_reference, WORKER",
            "from ansys_simulation_agent.apdl_workbench_v12.laser_release import load_model, read_reference, WORKER"),),
            "Workbench nozzle-source model adapter")
        scripts[name] = runtime_inputs.bind_engine(scripts[name])
        for name,body in scripts.items():
            compile(body,name,"exec")
            (stage/name).write_text(body,encoding="utf-8",newline="\n")
        data,zero,review = native.independent_reference(compiled,process_pin,code)
        with (stage/"THERMAL_REFERENCE.npz").open("xb") as stream:
            np.savez_compressed(stream,temperature_K=data["temperature_K"],alpha=data["alpha"],
                zero_temperature_K=zero["temperature_K"],HGEN_W_m3=data["hgen_W_m3"],
                laser_energy_J=data["laser_energy_J"],time_s=np.array([r["right_s"] for r in compiled.rows()]))
        project.write_exclusive(stage/native.REVIEW,review)
        pins = runtime_inputs.pins(source_kernel,baseline)
        pins.update({str(PROJECT/n):h for n,h in code.items()})
        pins.update({item["path"]:item["sha256"] for item in document["baseline_evidence"]})
        live = dict(pins)
        pins.update({str(root/p.relative_to(stage)):sha_file(p) for p in stage.rglob("*") if p.is_file()})
        release = {"case_id":case_id,"scope":case_id.upper()+"_SINGLE_RUN","version":case_id.upper()+"_R1",
            "status":STATUS,"engineering_policy":smp.POLICY,"process_policy":native.POLICY,
            "closeout_policy":production_closeout.POLICY,"mode":document["mode"],"resources":compiled.resources,
            "backend":compiled.backend,"storage_class":"smoke","compact":True,"resume":None,"master":"run.inp",
            "expected_solves":compiled.steps,"MAPDL_launches":0,"SOLVE_calls":0,
            "window":{"first":1,"last":compiled.steps,"global_steps":compiled.steps},"code":code,"files":pins,
            "model":{"payload_sha256":process_pin,"project_sha256":project.identity(document),
                     "mesh_sha256":compiled.definition.fingerprint()},"checkpoint_steps":list(compiled.checkpoints),
            "science_limits":native_model.LIMITS,"require_feedback_signal":False,
            "native_preflight_reference":runtime_inputs.readback(),"runtime_inputs":live}
        project.write_exclusive(stage/"OFFLINE_RELEASE.json",release)
        request = native_release.request(stage,release) | {"entry":str(root/"batch_entry.py"),
                  "release":str(root/"OFFLINE_RELEASE.json"),"scientific_reference":str(root/native.REVIEW)}
        project.write_exclusive(stage/"SINGLE_RUN_REQUEST.json",request)
        for name,digest in pins.items():
            p = Path(name)
            verified_sha(stage/p.relative_to(root) if p.is_relative_to(root) else p,digest)
        require(sum(p.read_bytes().splitlines().count(b"SOLVE") for p in target.glob("*.inp"))==compiled.steps,
                "Unexpected SOLVE budget in nozzle-source verification")
        load_model(stage,release)
        stage.rename(root)
    finally:
        if stage.exists():
            require(stage.resolve().parent==smp.CANDIDATES.resolve() and stage.name.startswith(".wb12_laser_stage_"),
                    "Unexpected nozzle-source staging location")
            shutil.rmtree(stage)
    verify(root)
    return root


def run_argv(candidate,grant,digest,evidence):
    root = project_path(candidate)
    verify(root)
    require(grant and digest and evidence, "Provide the formal grant, SHA and independent evidence path")
    return [sys.executable,"-I","-B","-X","utf8",str(root/"batch_entry.py"),"--native-coupled","--approval-file",
            str(project_path(grant)),"--approval-sha256",digest,"--evidence-root",str(project_path(evidence))]


def entry(root, options=None):
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--plan",action="store_true")
    choice.add_argument("--native-coupled",action="store_true")
    parser.add_argument("--approval-file")
    parser.add_argument("--approval-sha256")
    parser.add_argument("--evidence-root")
    args = parser.parse_args(options)
    root = project_path(root)
    release = verify(root)
    if args.plan:
        result = project.load_json(root/"SINGLE_RUN_REQUEST.json")
    else:
        smp.configure(root)
        grant = smp.approved_grant(root,release,args.approval_file,args.approval_sha256)
        require(grant.get("process_policy_approval")==native.POLICY and
                grant.get("production_closeout_policy")==release["closeout_policy"] and args.evidence_root,
                "The actual approval must bind the frozen process and closeout policies")
        spec = importlib.util.spec_from_file_location("signed_nozzle_source_process",root/native_release.ENGINE)
        engine = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(engine)
        with smp.launch_lock():
            result = engine.run(root,release,grant,smp.Evidence(project_path(args.evidence_root)))
    print(project.encoded(result).decode("utf-8"),end="")
    return 0 if args.plan or result["status"]=="NATIVE_PROCESS_VERIFIED" else 2
