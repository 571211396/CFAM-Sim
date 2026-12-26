"""Prepare and verify the 91-step native multitrack thermal–cure release."""

import argparse
from fractions import Fraction
import importlib.util
import inspect
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np

from ansys_simulation_agent.apdl_bpr_r3 import worker as base_worker
from ansys_simulation_agent.apdl_platform.paths import PROJECT, project_path
from ansys_simulation_agent.apdl_platform_phase2 import decks
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase3.replay import atomic_npz
from ansys_simulation_agent.apdl_platform_phase4 import runner as phase4_runner
from ansys_simulation_agent.apdl_platform_phase5_followup.coordinate_identity import coordinate_proof
from ansys_simulation_agent.apdl_platform_production import production_closeout
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.evidence import read_json, write_json
from ansys_simulation_agent.apdl_platform_smp.surface import save_lines
from ansys_simulation_agent.cure.kinetics import GAS_CONSTANT_J_MOLK

from . import native_model, native_window


NAME = "apdl_phase6_multitrack_hgen_91_20261203_r1"
SCOPE = "APDL_PHASE6_MULTITRACK_HGEN_91_20261203_SINGLE_RUN"
VERSION = "APDL_PHASE6_MULTITRACK_HGEN_91_20261203_R1"
STATUS = "OFFLINE_PREPARED_PHASE6_VARIABLE_MULTIMATERIAL_NATIVE_PENDING"
ENGINE = "signed_process_engine.py"
WORKER = "signed_process_dpf.py"
POLICY = "PHASE6_VARIABLE_CLOCK_MULTIMATERIAL_EXPLICIT_HGEN_POST_COMMIT_V1"
THERMAL_PASS = "FULL_PROCESS_JOINT_SCIENCE_VERIFIED"
PHASE4_BASE = "apdl_phase4_production_hgen_20261202"
PHASE4_SHA = "RETIRED_NOT_A_PUBLIC_INPUT"
GIB = 1024**3
CAPS = {"wall_seconds":900,"working_bytes":2*GIB,"owned_rss_bytes":3*GIB,"startup_ram_bytes":12*GIB,
        "startup_disk_bytes":12*GIB,"job_commit_bytes":12*GIB,"gate_seconds":30,"log_review_bytes":64*1024**2,
        "sample_freshness_seconds":8,"DPF_startup_seconds":120,"DPF_read_seconds":20,"DPF_shutdown_seconds":45,
        "job_exit_confirm_seconds":production_closeout.LICENSE_EXIT_SECONDS}
BACKEND = {"name":"ANSYS_BATCH_SMP","threads":1}
CONFIG = PROJECT/"config/apdl_templates/continuous_fiber_thermoset/phase6_shared_routes_synthetic.toml"
OFFLINE = PROJECT/"results/apdl_platform_phase6/20261203/full_process_preparation"
OFFLINE_PLAN_SHA = "RETIRED_NOT_A_PUBLIC_INPUT"
ENTRY = """from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__import__("os").environ["CFAM_HOME"]) / "src"))
from ansys_simulation_agent.apdl_platform_phase6.native_release import entry
if __name__ == "__main__":
    raise SystemExit(entry(ROOT))
"""


def substitute(text, replacements, label):
    for old,new in replacements:
        require(text.count(old) == 1, f"The frozen {label} does not contain exactly one {old[:100]!r}")
        text = text.replace(old,new,1)
    return text


def engine_bytes(base_pin):
    verified_sha(Path(phase4_runner.__file__),base_pin)
    run = substitute(inspect.getsource(phase4_runner.run), (
        ('        contract = checkpoint.binding(coupler, thermal_input_sha256=release["model"]["payload_sha256"],\n'
         '                                      dt=case.dt, code_files=release["code"])',
         '        contract = case.contract(coupler, release["model"]["payload_sha256"], release["code"])'),
        ('TrackedJob(caps["job_commit_bytes"])','ProductionJob(caps["job_commit_bytes"])'),
        ('maximum_requests=len(release["checkpoint_steps"])+2))',
         'maximum_requests=len(release["checkpoint_steps"])+2, worker=root/WORKER))'),
        ('operator = CoupledWindow(case, work, rows, limit, logs, worker, release,\n'
         '                                         sha_file(root/"OFFLINE_RELEASE.json"), coupler, contract)',
         'operator = ProcessWindow(case, work, rows, limit, logs, worker, release,\n'
         '                                         sha_file(root/"OFFLINE_RELEASE.json"), coupler, contract, read_reference(root))'),
        ('                        if done and code == 0:\n                            break',
         '                        if done:\n                            break'),
        ('                terminal = work/"batch_done.flag"\n'
         '                payload, pin = read_closed(terminal, work, publication=f"BATCH_JOB_DONE_{operator.last}")\n'
         '                require(payload is not None, "Native terminal marker absent")\n'
         '                monitor.publish(terminal, "NATIVE_BATCH_TERMINAL_MARKER", pin["sha256"], pin["identity"])\n'
         '                evidence.write_json("DPF_NATURAL_SHUTDOWN.json", worker.shutdown())\n'
         '                with monitor.job_lock:\n'
         '                    exits = job.exits(time.monotonic()+EXIT_CONFIRM_SECONDS, check=monitor.check)',
         '                wait_marker(monitor, job, logs, "batch_done.flag", f"BATCH_JOB_DONE_{operator.last}", seconds=caps["gate_seconds"])\n'
         '                exits = close_native_job(job, worker, monitor, evidence, caps, report["failures"])'),
        ('                report["scientific_status"] = "JOINT_STEPS_COMMITTED_PENDING_FINAL_READBACK"',
         '                report["process_science"] = operator.final_science()\n'
         '                report["scientific_status"] = "JOINT_STEPS_COMMITTED_PENDING_FINAL_READBACK"'),
        ('                            evidence.write_json("JOB_EXIT_AFTER_STOP.json", exits)',
         '                            exits["notifications"] = job.notifications()\n'
         '                            evidence.write_json("JOB_EXIT_AFTER_STOP.json", exits)'),
        ('report["scientific_status"] = "SHORT_WINDOW_JOINT_SCIENCE_VERIFIED"',
         'report["scientific_status"] = "FULL_PROCESS_JOINT_SCIENCE_VERIFIED"'),
        ('== "SHORT_WINDOW_JOINT_SCIENCE_VERIFIED"',
         '== "FULL_PROCESS_JOINT_SCIENCE_VERIFIED"'),
        ('report["status"] = ("NATIVE_WINDOW_VERIFIED"',
         'report["status"] = ("NATIVE_PROCESS_VERIFIED"'),
    ), "Phase 4 production runner")
    imports = """from contextlib import ExitStack, closing
from dataclasses import asdict
from pathlib import Path
import shutil
import time
import traceback
from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_bpr_r2.logs import StreamingLogs
from ansys_simulation_agent.apdl_bpr_r3.job_exit import EXIT_CONFIRM_SECONDS
from ansys_simulation_agent.apdl_bpr_r3.resident import ResidentReader
from ansys_simulation_agent.apdl_bpr_r3.runner import native_environment, observe_license, ready_preflight
from ansys_simulation_agent.apdl_platform_phase2.native import TimedMonitor, progress
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file
from ansys_simulation_agent.apdl_platform_phase5.runner import wait_marker
from ansys_simulation_agent.apdl_platform_phase6.native_release import load_model, read_reference, WORKER
from ansys_simulation_agent.apdl_platform_phase6.native_window import ProcessWindow
from ansys_simulation_agent.apdl_platform_production.production_closeout import ProductionJob, close_native_job
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.evidence import read_json

"""
    source = imports+run
    compile(source,ENGINE,"exec")
    return source.encode("utf-8")


def worker_bytes(base_pin, mesh_pin):
    verified_sha(Path(base_worker.__file__),base_pin)
    value = substitute(Path(base_worker.__file__).read_text("utf-8"), (
        ('    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))',
         '    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"src"))'),
        ('        header = json.dumps(metadata, separators=(",", ":"), allow_nan=False).encode("ascii")',
         '        from ansys_simulation_agent.apdl_platform_phase6.native_release import process_mesh_proof\n'
         f'        metadata.update(process_mesh_proof(model, source, Path(__file__).resolve().parent, "{mesh_pin}"))\n'
         '        header = json.dumps(metadata, separators=(",", ":"), allow_nan=False).encode("ascii")'),
    ), "resident DPF")
    compile(value,WORKER,"exec")
    return value.encode("utf-8")


def process_mesh_proof(model, source, root, pin):
    if source.name == "dpf_startup_check.rth":
        return {}
    path = root/"NATIVE_MESH.json"
    verified_sha(path,pin)
    definition = read_json(path)
    mesh = model.metadata.meshed_region
    ids = np.arange(1,len(definition["nodes"])+1)
    require(np.array_equal(np.sort(mesh.nodes.scoping.ids),ids), "DPF thermal coordinate IDs changed")
    field = mesh.nodes.coordinates_field
    actual = np.stack([field.get_entity_data_by_id(int(i)).reshape(3) for i in ids])
    proof = coordinate_proof(np.asarray(definition["nodes"],dtype=np.float64),actual)
    p = definition["connectivity_1_based"]
    native = [list(mesh.elements.element_by_id(i).node_ids) for i in range(1,len(p)+1)]
    require(native == p, "The native thermal solid connectivity does not match the signed mesh")
    return {"path_process_solid_topology_verified":True,"coordinate_readback":proof}


def load_model(root, release):
    case = native_model.ProcessModel(root/"process.toml",release["process_case"],release["resources"],
                                     release["checkpoint_steps"])
    digest = release["model"]["payload_sha256"]
    require(case.steps == release["expected_solves"],"The physical pipeline does not match the signed step count")
    return case, case.coupler(digest)


def read_reference(root):
    with np.load(root/"THERMAL_REFERENCE.npz",allow_pickle=False) as f:
        return {key:f[key] for key in ("temperature_K","alpha","zero_temperature_K")}


def check_frozen_multitrack(model, from_saved):
    require(model.steps == 91 and model.mesh.node_count == 75 and len(model.conn) == 32,
            "The frozen cross-ply candidate has 91 steps, 75 nodes and 32 thermal solids")
    inv = model.inputs()
    require(json.loads(json.dumps(inv["process"])) ==
            {key:from_saved[key] for key in inv["process"]}, "Frozen path, geometry, load or material orientation changed")
    require({str(k):v for k,v in model.cards.items()} == from_saved["synthetic_materials"]
            and model.settings == from_saved["process_controls"],
            "Frozen thermal, chemical or mechanical parameters changed")
    steps = model.process.intervals
    require(sum(bool(f.born.any()) for f in steps) == 12 and sum(int(f.born.sum()) for f in steps) == 24
            and int((model.definition.first_active_step == 0).sum()) == 8
            and steps[58].right_s == 12 and steps[-1].right_s == 20
            and min(f.right_s-f.left_s for f in steps) == Fraction("1/16")
            and max(f.right_s-f.left_s for f in steps) == Fraction("1/4"),
            "The original birth and variable-step timeline changed")


def verify(root):
    release = read_json(root/"OFFLINE_RELEASE.json")
    require(root.parent == smp.CANDIDATES and root.name == NAME
            and release["case_id"] == NAME and release["scope"] == SCOPE and release["version"] == VERSION
            and release["status"] == STATUS and release["engineering_policy"] == smp.POLICY
            and release["process_policy"] == POLICY and release["closeout_policy"] == production_closeout.POLICY
            and release["resources"] == CAPS and release["backend"] == BACKEND
            and release["science_limits"] == native_model.LIMITS and release["expected_solves"] == 91
            and release["expected_solves"] == release["window"]["global_steps"] == release["window"]["last"]
            and release["window"]["first"] == 1 and release["MAPDL_launches"] == release["SOLVE_calls"] == 0
            and release["checkpoint_steps"] == list(native_model.CHECKPOINTS)
            and release["python"] == str(Path(sys.executable).resolve()),
            "Unrecognized signed native process, resources or validation thresholds")
    pins = release["files"]
    for path,digest in pins.items():
        verified_sha(path,digest)
    require((root/ENGINE).read_bytes() == engine_bytes(pins[str(Path(phase4_runner.__file__).resolve())])
            and (root/WORKER).read_bytes() == worker_bytes(pins[str(Path(base_worker.__file__).resolve())],
                   pins[str(root/"NATIVE_MESH.json")]),
            "The signed controller or DPF process changed")
    model,_ = load_model(root,release)
    check_frozen_multitrack(model,read_json(OFFLINE/"PROCESS_INPUT.json"))
    require(json.loads(json.dumps(model.inputs())) == read_json(root/"PROCESS_INPUT.json")
            and json.loads(json.dumps(model.rows())) == read_json(root/"thermal/STEP_EQUIVALENCE.json"),
            "The signed variable increment definitions do not recompile")
    expected = thermal_decks(model)
    actual = {path.name:path.read_text("ascii").splitlines() for path in (root/"thermal").glob("*.inp")}
    require(actual == expected and sum(v.count("SOLVE") for v in actual.values()) == release["expected_solves"]
            and actual["run.inp"][-1] == "/EXIT,NOSAVE", "Unexpected native input or solve count")
    return release


def thermal_decks(model):
    result = {"model.inp":list(model.solid_deck())}
    for i in range(1,model.steps+1):
        result.update(model.commands(i))
    result["run.inp"] = decks.master_deck([model.tag(i) for i in range(1,model.steps+1)],model.steps,True)+["/EXIT,NOSAVE"]
    return result


def approval(root, release):
    return {"decision":"APPROVE_SINGLE_START","scope":release["scope"],"version":release["version"],
            "entry_sha256":sha_file(root/"batch_entry.py"),"release_sha256":sha_file(root/"OFFLINE_RELEASE.json")}


def request(root, release):
    return {"request_only":True,"authorized":False,"requested_starts":1,"expected_solves":release["expected_solves"],
            "entry":str(root/"batch_entry.py"),"release":str(root/"OFFLINE_RELEASE.json"),
            "backend":release["backend"],"resources":release["resources"],"process_policy":release["process_policy"],
            "closeout_policy":release["closeout_policy"],"science_limits":release["science_limits"],
            "checkpoint_steps":release["checkpoint_steps"],"standalone_approval_json":approval(root,release)}


def build():
    smp.configure()
    base, root = smp.CANDIDATES/PHASE4_BASE, smp.CANDIDATES/NAME
    require(not root.exists(),"Use a new native candidate directory")
    verified_sha(base/"OFFLINE_RELEASE.json",PHASE4_SHA)
    old = read_json(base/"OFFLINE_RELEASE.json")
    base_code = Path(phase4_runner.__file__).resolve()
    old_pins = old["files"]
    for p in (base/"atomic_ack.py",base_code,Path(base_worker.__file__).resolve()):
        verified_sha(p,old_pins[str(p)])
    verified_sha(OFFLINE/"NATIVE_VALIDATION_PLAN.json",OFFLINE_PLAN_SHA)
    reference_plan = read_json(OFFLINE/"NATIVE_VALIDATION_PLAN.json")
    for name,pin in reference_plan["files"].items():
        verified_sha(PROJECT/name,pin)
    model = native_model.ProcessModel(CONFIG,"two_material",CAPS,native_model.CHECKPOINTS)
    check_frozen_multitrack(model,read_json(OFFLINE/"PROCESS_INPUT.json"))
    root.mkdir()
    (root/"config").mkdir()
    (root/"thermal").mkdir()
    shutil.copyfile(base/"atomic_ack.py",root/"atomic_ack.py")
    shutil.copyfile(CONFIG,root/"process.toml")
    (root/"config/ack_case.toml").write_bytes(b"[numerical]\nmax_steps = 91\n")
    (root/"batch_entry.py").write_text(ENTRY,encoding="ascii",newline="\n")
    process_input = root/"PROCESS_INPUT.json"
    write_json(process_input,model.inputs())
    process_pin = sha_file(process_input)
    write_json(root/"thermal/STEP_EQUIVALENCE.json",model.rows())
    for name,lines in thermal_decks(model).items():
        save_lines(root/"thermal"/name,lines)
    inv = model.inputs()["process"]
    mesh = root/"NATIVE_MESH.json"
    write_json(mesh,{k:inv[k] for k in ("nodes","connectivity_1_based","mesh_sha256")})
    (root/ENGINE).write_bytes(engine_bytes(old_pins[str(base_code)]))
    base_worker_pin = old_pins[str(Path(base_worker.__file__).resolve())]
    (root/WORKER).write_bytes(worker_bytes(base_worker_pin,sha_file(mesh)))
    code = old["code"] | {Path(u.__file__).resolve().relative_to(PROJECT).as_posix():sha_file(Path(u.__file__).resolve())
                        for u in (native_model,native_window,production_closeout)}
    code[Path(__file__).resolve().relative_to(PROJECT).as_posix()] = sha_file(Path(__file__))
    coupler = model.coupler(process_pin)
    solid = native_model.physics_reference(model,coupler,model.contract(coupler,process_pin,code))
    one = model.coupler(process_pin,scheme="oneway")
    zero = native_model.physics_reference(model,one,model.contract(one,process_pin,code))
    estimate = np.load(OFFLINE/"ACCEPTED_OFFLINE_FIELDS.npz",allow_pickle=False)
    with estimate:
        active_difference, signal = 0.,0.
        for j,frame in enumerate(model.process.intervals):
            live = np.unique(model.definition.connectivity[frame.active])
            active_difference = max(active_difference,float(np.abs(solid["temperature_K"][j,live]-
                                                                   estimate["temperature_K"][j,live]).max()))
            signal = max(signal,float(np.abs(solid["temperature_K"][j,live]-
                                              zero["temperature_K"][j,live]).max()))
    e = max(row["cure_E_J_mol"] for row in model.cards.values())
    eta = e/(GAS_CONSTANT_J_MOLK*285.**2)*native_model.LIMITS["global_active_temperature_abs_K"]
    alpha_bound = math.expm1(eta)*math.exp(eta)/math.e
    require(signal >= 8*native_model.LIMITS["global_active_temperature_abs_K"]
            and alpha_bound < native_model.LIMITS["global_active_alpha_abs"],
            "Offline signal or Arrhenius sensitivity does not support the comparison tolerances")
    atomic_npz(root/"THERMAL_REFERENCE.npz",temperature_K=solid["temperature_K"],alpha=solid["alpha"],
               zero_temperature_K=zero["temperature_K"],HGEN_W_m3=solid["hgen_W_m3"],
               laser_energy_J=solid["laser_energy_J"],time_s=np.array([r["right_s"] for r in model.rows()]))
    write_json(root/"INDEPENDENT_PREPARATION_EVIDENCE.json",{
        "native_launches":0,"scheme":"EXPLICIT_REFERENCE_WITH_NATIVE_DISCRETE_MATRICES",
        "film_matrix":"QUAD4_DIAGONAL_CONSTANT_FILM", "thermal_mass":"LUMPED_SOLID278_CONSTANT_CP",
        "inactive_conductivity_multiplier":native_model.SURVIVAL, "inactive_capacity_and_load":0.,
        "right_endpoint_time_integration":"BACKWARD_EULER_EXACT_INTERVAL_LENGTH",
        "laser_equivalence":"Two independent SURF152 face types, qA/4 for each node under uniform HFLUX",
        "deadzones_vs_original_active_only_max_temp_abs_K":active_difference,
        "offline_active_HGEN_signal_K":signal,"alpha_sensitivity_ceiling":alpha_bound,
        "maximum_temperature_reference_tolerance_K":native_model.LIMITS["global_active_temperature_abs_K"],
        "cumulative_energy_ledger":solid["ledger"],"zero_HGEN_cumulative_energy_ledger":zero["ledger"]})
    paths = set(Path(p) for p in old_pins)
    paths.update(p for p in root.rglob("*") if p.is_file())
    local = Path(__file__).resolve().parent
    paths.update(local/name for name in ("__init__.py","cases.py","geometry.py","paths.py","replay.py","thermal.py",
                                         "native_model.py","native_window.py","native_release.py"))
    paths.update((PROJECT/"src/ansys_simulation_agent/apdl_platform_phase5_followup/coordinate_identity.py",
                  PROJECT/"src/ansys_simulation_agent/apdl_platform_phase5_followup/fixtures.py",
                  PROJECT/"src/ansys_simulation_agent/apdl_platform_phase5/runner.py",
                  Path(production_closeout.__file__).resolve(),base/"OFFLINE_RELEASE.json",CONFIG,
                  OFFLINE/"NATIVE_VALIDATION_PLAN.json"))
    paths.update(PROJECT/name for name in reference_plan["files"])
    pins = {}
    for p in sorted(paths):
        digest = sha_file(p)
        require(old_pins.get(str(p),digest) == digest, f"Frozen Phase 4 dependency changed: {p}")
        pins[str(p)] = digest
    rel = {"case_id":NAME,"scope":SCOPE,"version":VERSION,"status":STATUS,"engineering_policy":smp.POLICY,
           "process_policy":POLICY,"closeout_policy":production_closeout.POLICY,"resources":CAPS,"backend":BACKEND,
           "expected_solves":91,"MAPDL_launches":0,"SOLVE_calls":0,"storage_class":"smoke","compact":True,"resume":None,
           "window":{"first":1,"last":91,"global_steps":91},"master":"run.inp","process_case":"two_material",
           "model":{"payload_sha256":process_pin,"mesh_sha256":model.definition.fingerprint()},
           "python":str(Path(sys.executable).resolve()),"checkpoint_steps":list(native_model.CHECKPOINTS),
           "science_limits":native_model.LIMITS,"native_preflight_reference":old["native_preflight_reference"],
           "code":code,"files":pins}
    write_json(root/"OFFLINE_RELEASE.json",rel)
    write_json(root/"SINGLE_RUN_REQUEST.json",request(root,verify(root)))
    return root


def entry(root, options=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan",action="store_true")
    mode.add_argument("--native-coupled",action="store_true")
    parser.add_argument("--approval-file")
    parser.add_argument("--approval-sha256")
    parser.add_argument("--evidence-root")
    args = parser.parse_args(options)
    root = project_path(root)
    smp.configure(root)
    release = verify(root)
    if args.plan:
        result = request(root,release)
        require(result == read_json(root/"SINGLE_RUN_REQUEST.json"),"Standalone approval does not match the signed publication")
    else:
        approved = smp.approved_grant(root,release,args.approval_file,args.approval_sha256)
        require(approved.get("process_policy_approval") == POLICY
                and approved.get("production_closeout_policy") == production_closeout.POLICY and args.evidence_root,
                "A real approval for the signed variable process and production closeout is required")
        spec = importlib.util.spec_from_file_location("signed_phase6_process",root/ENGINE)
        engine = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(engine)
        with smp.launch_lock():
            result = engine.run(root,release,approved,smp.Evidence(project_path(args.evidence_root)))
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    return 0 if args.plan or result["status"] == "NATIVE_PROCESS_VERIFIED" else 2
