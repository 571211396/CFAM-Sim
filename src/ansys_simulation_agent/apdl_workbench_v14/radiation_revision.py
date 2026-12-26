"""Reissue a used V1.4 thermal candidate with the proved Q4 radiative reference."""

import math
from pathlib import Path
import shutil

import numpy as np

from ansys_simulation_agent.apdl_bpr_r2.reader import parse_payload
from ansys_simulation_agent.apdl_bpr_r3.worker import result_header
from ansys_simulation_agent.apdl_platform.paths import PROJECT, project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase4 import checkpoint
from ansys_simulation_agent.apdl_platform_phase6 import native_release
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.surface_run import vector
from ansys_simulation_agent.apdl_workbench import native, project
from ansys_simulation_agent.apdl_workbench_v13 import result_cleanup

from . import native_data, reference, release, surf152_reference as corrected


PREFIX = "wb14_surf152_r2_"
POLICY = "WORKBENCH_V14_SUBSTRATE_THERMOCHEMICAL_SURF152_NODAL_HF_V2"
ENTRY = release.ENTRY.replace("apdl_workbench_v14.release","apdl_workbench_v14.radiation_revision")
WORKER = release.WORKER
REPLAY = "ORIGINAL_NATIVE_SURFACE_REPLAY.json"


def load_model(path, meta):
    model,coupler = release.load_model(path,meta)
    return corrected.bind(model),coupler


def adapt_engine(body):
    return native_release.substitute(body,(
        ("from ansys_simulation_agent.apdl_workbench_v14.release import load_model, WORKER",
         "from ansys_simulation_agent.apdl_workbench_v14.radiation_revision import load_model, WORKER"),
        ("from ansys_simulation_agent.apdl_workbench_v14.runtime import window as ProcessWindow",
         "from ansys_simulation_agent.apdl_workbench_v14.surf152_reference import window as ProcessWindow"),
    ),"二阶 Q4 辐射通道")


def replay(candidate, evidence, index_sha256):
    meta = release.verify(candidate)
    root,location,index,source_pin,pins,receipt,work = native_data.authenticated_run(candidate,evidence,index_sha256)
    require(receipt["status"]=="FAIL_OR_BLOCKED" and receipt["SOLVE_calls"]==1 and receipt["committed_steps"]==0
            and receipt["progress"]["native_exported_step_numbers"]==[1] and receipt.get("resource_fault") is None
            and "原生辐射/对流/激光率" in receipt["failures"]["run"]["detail"],
            "辐射回放需要已归档的原始首步面热量阻断案例")
    model,coupler = load_model(root,meta)
    step = model.interval(1)
    native_pair = {ext:work/f"check001.{ext}" for ext in ("db","rth")}
    pair_hash = {ext:verified_sha(path,pins[str(path)]) for ext,path in native_pair.items()}
    replies = []
    for path in work.glob("resident_*_*.reply"):
        if str(path) in pins:
            doc = project.load_json(verified_path(path,pins))
            if doc.get("state")=="READ" and doc["rth"]["sha256"]==pair_hash["rth"]:
                require(doc["rth"]["name"]=="check001.rth" and doc["db"]["name"]=="check001.db"
                        and doc["db"]["sha256"]==pair_hash["db"],"DPF 数据库身份或取证时刻不符")
                replies.append(path)
    require(len(replies)==1,"首步独立 DPF 回读证据缺失或身份重复")
    head = result_header(native_pair["rth"])
    payload = replies[0].with_suffix(".bin")
    indep,proof = parse_payload(native_data.read(payload,pins),nodes=model.mesh.node_count,
        elements=len(model.conn)+model.rows()[0]["face_count"],native_time=float(step.right_s-step.left_s))
    temp_path = work/"t001.txt"
    t_bytes = temp_path.read_bytes()
    temperature = vector(t_bytes,len(indep))
    require(head["PrecKey"]==0 and proof["path_process_solid_topology_verified"] is True
            and np.array_equal(temperature.view("<u8"),indep.view("<u8")),"原生首步温度、拓扑或双精度回读不一致")
    dims = (model.rows()[0]["face_count"],len(model.conn))
    ids,areas,rates = [vector(native_data.read(work/f"{name}001.txt",pins),dims[0])
                      for name in ("sid","area","flux")]
    hgen,volume,active = [vector(native_data.read(work/f"{name}001.txt",pins),dims[1])
                          for name in ("nhgen","nvol","live")]
    require(np.array_equal(active,np.where(step.active,1.,-1.)),"原始 PRE 活动域不符")
    expected,face_indices,parts = corrected.face_rates(model,step,temperature,areas)
    limits = meta["science_limits"]
    require(np.array_equal(ids,expected) and np.allclose(areas,model.faces.areas[face_indices],
            atol=0.,rtol=limits["surface_area_relative"]),"原生表面标识或面积不符")
    split = np.split(rates,np.cumsum([len(part) for part in parts[:-1]]))
    labels = ("convection","laser","radiation")
    errors = {k:float(np.max(np.abs(a-b),initial=0)) for k,a,b in zip(labels,split,parts,strict=True)}
    require(all(np.allclose(a,b,rtol=limits["surface_rate_relative"],atol=limits["surface_rate_abs_W"])
                for a,b in zip(split,parts,strict=True)),"Q4 辐射与原首步原生读回仍不一致")
    nrad = len(parts[-1])
    Tn = temperature[model.faces.nodes[face_indices[-nrad:]]]
    mean = Tn.mean(axis=1)
    old = model.radiation.interpolate(mean)*(mean-model.radiation.environment_K)*areas[-nrad:]
    tcross = np.searchsorted(model.radiation.grid_K,Tn)
    actual = split[-1]
    violation = np.abs(actual-old)>limits["surface_rate_abs_W"]+limits["surface_rate_relative"]*np.abs(old)
    dt = float(step.right_s-step.left_s)
    surface = {f"{k}_J":math.fsum(values)*dt for k,values in zip(labels,split,strict=True)}
    contract = project.load_json(verified_path(location/"JOINT_CONTRACT.json",pins))
    require(contract==model.contract(coupler,meta["model"]["payload_sha256"],meta["code"]),"原始联合材料合同不同")
    before = coupler.initial(np.full(len(temperature),model.start_temperature),checkpoint.identity(contract))
    seed = model.physics.seed(before.temperature_K,before.active,step)
    trial = model.physics.prepare(step,before.temperature_K,seed)(hgen)
    active_nodes = np.unique(model.definition.connectivity[step.active])
    max_T_error = float(np.max(np.abs(temperature[active_nodes]-trial.temperature_K[active_nodes])))
    require(max_T_error<=limits["local_active_temperature_abs_K"],"修订参考无法复核首步原生温度")
    birth,stored = model.physics.energy(step,before.temperature_K,seed,temperature)
    discrete = model.physics.time_discrete_storage_J(step,seed,temperature)
    reaction = float(np.dot(volume,hgen))*dt
    boundary = surface["convection_J"]+surface["radiation_J"]
    input_J = surface["laser_J"]+reaction-boundary
    physical_residual,discrete_residual = input_J+birth-stored,input_J-discrete
    used = {"t001.txt":sha_file(temp_path)}
    for file in (*native_pair.values(),replies[0],payload,*(work/f"{key}001.txt" for key in
            ("live","sid","area","flux","nhgen","nvol"))):
        used[file.name] = pins[str(file)]
    return {"status":"NONCOMMITTED_NATIVE_STEP_1_REPLAY","source_release_sha256":source_pin,
        "source_native_evidence":str(location),"source_native_index_sha256":index,
        "source_receipt_sha256":pins[str(location/"BATCH_NATIVE_RECEIPT.json")],
        "native_launches":1,"native_SOLVE":1,"formally_committed_steps":0,
        "physical_step":1,"physical_time_exact_s":str(step.right_s),
        "original_job_termination":receipt["shutdown"],"licenses":receipt["licenses"],
        "independent_native_readback":{"rth_header":head,"worker_metadata":proof,"temperature_matches_bitwise":True},
        "surface_reference_method":corrected.METHOD,"original_radiation_centroid_max_error_W":float(np.max(np.abs(actual-old))),
        "faces_violating_original_gate":int(violation.sum()),"radiative_faces":nrad,
        "faces_crossing_table_knot":int((np.ptp(tcross,axis=1)>0).sum()),"corrected_max_error_by_category_W":errors,
        "energy_J":surface | {"HGEN_J":reaction,"physical_residual_J":physical_residual,"discrete_residual_J":discrete_residual},
        "corrected_independent_max_active_temperature_error_K":max_T_error,"source_file_hashes":used,
        "science_limits_unchanged":limits,"new_MAPDL_launches":0,"new_SOLVE_calls":0}


def verified_path(path, pins):
    verified_sha(path,pins[str(path)])
    return path


def copy_paths(parent):
    names = (native.MODEL,"PROCESS_INPUT.json","NATIVE_MESH.json","atomic_ack.py",WORKER,native.WINDOW,"config/ack_case.toml")
    return {parent/name for name in names} | {p for p in (parent/"thermal").iterdir() if p.is_file()}


def publish(candidate, evidence, index_sha256):
    parent = project_path(candidate)
    original = release.verify(parent)
    audit = replay(parent,evidence,index_sha256)
    static_code = [Path(__file__).resolve(),Path(corrected.__file__).resolve()]
    code = original["code"] | {p.relative_to(PROJECT).as_posix():sha_file(p) for p in static_code}
    name = PREFIX+project.identity({"old":audit["source_release_sha256"],"proof":audit,"code":code})[:12].lower()
    root = smp.CANDIDATES/name
    if root.exists():
        verify(root)
        return root
    model,_ = load_model(parent,original)
    with release.staging("nodalhf") as stage:
        for source in sorted(copy_paths(parent)):
            target = stage/source.relative_to(parent)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,target)
        (stage/"batch_entry.py").write_text(ENTRY,encoding="ascii",newline="\n")
        body = adapt_engine((parent/native_release.ENGINE).read_text("utf-8"))
        compile(body,native_release.ENGINE,"exec")
        (stage/native_release.ENGINE).write_text(body,encoding="utf-8",newline="\n")
        notes = reference.build(model,stage,original["model"]["payload_sha256"],code)
        original_note = project.load_json(parent/native.REVIEW)
        project.write_exclusive(stage/native.REVIEW,notes | {"plan":original_note["plan"],"space":original_note["space"],
             "surface_reference_method":corrected.METHOD})
        project.write_exclusive(stage/REPLAY,audit)
        signed = original["runtime_inputs"]|{str(p):sha_file(p) for p in static_code}
        signed[str(parent/"OFFLINE_RELEASE.json")] = audit["source_release_sha256"]
        meta = original | release.identity(name,release.STATUS,POLICY) | {"code":code,"runtime_inputs":signed,
            "supersedes_native_candidate":str(parent),"surface_reference_method":corrected.METHOD,
            "source_replay_sha256":sha_file(stage/REPLAY)}
        release.commit(stage,root,meta,signed)
    verify(root)
    return root


def verify(path):
    root = project_path(path)
    meta = release.verify_inventory(root)
    require(root.name.startswith(PREFIX) and meta["process_policy"]==POLICY
            and meta["surface_reference_method"]==corrected.METHOD,"签名 Q4 辐射修订身份不一致")
    parent = project_path(meta["supersedes_native_candidate"])
    source = release.verify(parent)
    record = project.load_json(verified_path(root/REPLAY,{str(root/REPLAY):meta["source_replay_sha256"]}))
    require(record["source_release_sha256"]==sha_file(parent/"OFFLINE_RELEASE.json")
            and record["science_limits_unchanged"]==source["science_limits"]
            and record["formally_committed_steps"]==0 and record["new_MAPDL_launches"]==0,"原生首步回放谱系不一致")
    gates = ("expected_solves","resources","engineering_policy","closeout_policy","backend","science_limits",
             "mode","model","window","checkpoint_steps","resource_estimate","reference_files","runtime_inputs")
    require(all(meta[key]==source[key] for key in gates if key!="runtime_inputs")
            and all(meta["runtime_inputs"].get(p)==h for p,h in source["runtime_inputs"].items()),
            "Q4 辐射修订改变了原求解范围、资源或科学门限")
    require({p.name for p in (root/"thermal").iterdir()}=={p.name for p in (parent/"thermal").iterdir()}
            and all(meta["files"][str(root/p.relative_to(parent))]==source["files"][str(p)] for p in copy_paths(parent)),
            "Q4 辐射修订改变了原 APDL 命令、模型或原生结果抽取")
    require((root/native_release.ENGINE).read_text("utf-8")==adapt_engine((parent/native_release.ENGINE).read_text("utf-8"))
            and (root/"batch_entry.py").read_text("ascii")==ENTRY
            and project.load_json(root/"SINGLE_RUN_REQUEST.json")["standalone_approval_json"]==native_release.approval(root,meta),
            "Q4 辐射执行入口或批准对象不匹配")
    return meta


def entry(path, options=None):
    return release.entry(path,options,verify_candidate=verify)
