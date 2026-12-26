"""Seal next-channel candidates without mutating the validated V1.3 runner."""

import argparse
from contextlib import contextmanager
import importlib.util
from pathlib import Path
import shutil
from uuid import uuid4

import numpy as np

from ansys_simulation_agent.apdl_platform.paths import PROJECT, project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase6 import native_model, native_release
from ansys_simulation_agent.apdl_platform_production import production_closeout
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.surface import save_lines
from ansys_simulation_agent.apdl_workbench import native, project
from ansys_simulation_agent.apdl_workbench_v13 import production_model as stable
from ansys_simulation_agent.apdl_workbench_v13 import result_cleanup, retention, runtime_inputs, track_release

from . import joint_store, model as models, reference


POLICY = "WORKBENCH_V14_SUBSTRATE_THERMOCHEMICAL_PRODUCTION_V1"
PREFIX = "wb14_thermal_"
STATUS = "OFFLINE_PREPARED_WB14_THERMOCHEMICAL_PENDING"
WORKER = track_release.WORKER
ENTRY = track_release.PRODUCTION_ENTRY.replace("apdl_workbench_v13.track_release","apdl_workbench_v14.release")


def code_inventory(baseline):
    package = Path(__file__).resolve().parent
    paths = [package/name for name in ("material_tables.py","heat.py","model.py","reference.py","runtime.py","joint_store.py","release.py")]
    return track_release.code_inventory(baseline) | {p.relative_to(PROJECT).as_posix():sha_file(p) for p in paths}


def scripts(base, baseline, mesh_pin):
    scripts = track_release.engine_scripts(base,baseline,mesh_pin,production=True)
    scripts["batch_entry.py"] = ENTRY
    scripts[native_release.ENGINE] = native_release.substitute(scripts[native_release.ENGINE],(
        ("from ansys_simulation_agent.apdl_workbench_v13.track_release import load_model, read_reference, WORKER",
         "from ansys_simulation_agent.apdl_workbench_v14.release import load_model, WORKER"),
        ("from ansys_simulation_agent.apdl_workbench_v13.production_runtime import Monitor as TimedMonitor, window as ProcessWindow, locked_reference",
         "from ansys_simulation_agent.apdl_workbench_v13.production_runtime import Monitor as TimedMonitor\n"
         "from ansys_simulation_agent.apdl_workbench_v14.runtime import window as ProcessWindow\n"
         "from ansys_simulation_agent.apdl_workbench_v14.reference import locked as locked_reference"),
    ),"温变及反应热生产参考")
    old = ('        old = heat.lump(self.joint.active)\n'
           '        born = heat.lump(frame.born)\n'
           '        ambient = self.case.initial\n'
           '        birth = float(np.dot(born,self.seed-ambient))\n'
           '        stored = float(np.dot(old+born,temp-ambient))\n'
           '        storage_increment = stored-float(np.dot(old,self.joint.temperature_K-ambient))')
    scripts[native.WINDOW] = native_release.substitute(scripts[native.WINDOW],(
        (old,"        birth, storage_increment = heat.energy(frame,self.joint.temperature_K,self.seed,temp)\n"
             "        surfaces.update(self.discrete_balance(frame,temp,laser,film,hgen,volume))"),
        ("denom = total.laser_J+total.reaction_J+abs(total.birth_J)","denom = self.case.energy_scale(total)"),
        ('"physical_enthalpy_pass":True,"physical_time_s"', '"physical_enthalpy_pass":True,"physical_energy_scale_J":denom,"physical_time_s"'),
        ("        state_pin = checkpoint.save(statefile,state=state,contract=self.contract,accepted=accepted)",
         "        from ansys_simulation_agent.apdl_workbench_v14 import joint_store\n"
         "        state_pin = joint_store.save(statefile,state=state,contract=self.contract,accepted=accepted,\n"
         "                                    coupler=self.coupler,reversible=row['checkpoint'])"),
        ),
        "共同温变显焓积分")
    return scripts


def audit(model, decks):
    """Check base deck proof plus a distinct radiative overlay lifetime."""
    reduced = dict(decks)
    for row,frame in zip(model.rows(),model.process.intervals,strict=True):
        tag = row["tag"]
        commands = decks[f"film{tag}.inp"]
        offsets = [i for i,line in enumerate(commands) if line=="ET,4,152"]
        rad = model.radiant_ids(frame)
        require(bool(offsets)==bool(len(rad)),"辐射覆盖与外露面目录不一致")
        if offsets:
            rad_file_names = [line.split(",")[1]+".inp" for line in commands[offsets[0]:]
                              if line.startswith("/INPUT,rad_group")]
            native_ids = sorted(int(line.split(",")[1]) for name in rad_file_names for line in decks[name] if line.startswith("EN,"))
            require(native_ids==model.radiant_face_number(rad).tolist() and len(set(native_ids))==len(native_ids)
                    and np.array_equal(rad,model.physics.radiation_faces_for(frame)),
                    "辐射重复加载、活动外表面或独立积分的身份不一致")
            reduced[f"film{tag}.inp"] = commands[:offsets[0]]
        require(len(rad)+len(model.surface_values(frame)[0])==row["face_count"],"求解表面数不一致")
    result = stable.audit_decks(model,reduced)
    return result | {"radiation_group_files":len(model.radiant_sections),
                     "surface_balance":"INDEPENDENT_MODELED_HF_AND_NATIVE_HFCTOT"}


def budget(model, decks):
    estimate = track_release.resource_plan(model,decks,model.rows())
    arrays = reference.sizes(model)
    chemistry = joint_store.state_budget(model,1,model.steps,model.checkpoints)
    total = estimate["conditional_working_estimate_bytes"] + chemistry + sum(arrays.values())
    working = len(model.conn)*(24576 if model.physics.variable else 16384) + model.mesh.node_count*512
    require(working <= model.resources["controller_rss_bytes"],"独立稀疏参考估算超过控制器 RSS 预算")
    require(total <= model.resources["working_bytes"],
            "签名前估算含 Gauss8、原生检查点和独立场文件，超出工作数据预算")
    return estimate | {"conditional_working_estimate_bytes":total,"chemical_history_reserve_bytes":chemistry,
                       "independent_reference_bytes":sum(arrays.values()),"independent_sparse_working_estimate_bytes":working}


@contextmanager
def staging(key):
    stage = smp.CANDIDATES/f".wb14_{key}_{uuid4().hex}"
    stage.mkdir()
    try:
        yield stage
    finally:
        if stage.exists():
            require(stage.resolve().parent == smp.CANDIDATES.resolve() and stage.name.startswith(f".wb14_{key}_"),
                    "编译暂存目录不一致")
            shutil.rmtree(stage)


def commit(stage, root, meta, live, *, request=native_release.request):
    local = {str(root/p.relative_to(stage)):sha_file(p) for p in stage.rglob("*") if p.is_file()}
    meta = meta | {"files":live | local}
    project.write_exclusive(stage/"OFFLINE_RELEASE.json",meta)
    ask = request(stage,meta) | {"candidate":str(root),"entry":str(root/"batch_entry.py"),
                                "release":str(root/"OFFLINE_RELEASE.json")}
    project.write_exclusive(stage/"SINGLE_RUN_REQUEST.json",ask)
    for place,pin in meta["files"].items():
        p = Path(place)
        verified_sha(stage/p.relative_to(root) if p.is_relative_to(root) else p,pin)
    stage.rename(root)


def identity(case, status, policy):
    return {"case_id":case,"scope":case.upper()+"_SINGLE_RUN","version":case.upper()+"_R1",
            "status":status,"process_policy":policy,"MAPDL_launches":0,"SOLVE_calls":0}


def verify_inventory(root):
    meta = project.load_json(root/"OFFLINE_RELEASE.json")
    require(root.parent==smp.CANDIDATES and meta["case_id"]==root.name
            and not (root/"TEST_CANDIDATE_RETIRED.json").exists(),"请选择发布目录中的在用签名候选")
    covered = {Path(p) for p in meta["files"] if Path(p).is_relative_to(root)}
    require(covered | {root/"OFFLINE_RELEASE.json",root/"SINGLE_RUN_REQUEST.json"} ==
            {p for p in root.rglob("*") if p.is_file()}, "发布目录内容已改变")
    for name,digest in meta["files"].items():
        verified_sha(name,digest)
    require(all(meta[k]==v for k,v in identity(root.name,meta["status"],meta["process_policy"]).items()),
            "候选身份或启动次数已改变")
    return meta


def load_model(root, meta):
    path = root/"PROCESS_INPUT.json"
    m = models.compile_document(project.read_project(root/native.MODEL),root).model
    pin = verified_sha(path,meta["model"]["payload_sha256"])
    require(project.identity(m.doc)==meta["model"]["project_sha256"] and m.steps==meta["window"]["global_steps"]
            and project.encoded(m.inputs())==path.read_bytes() and m.backend==meta["backend"]
            and m.definition.fingerprint()==meta["model"]["mesh_sha256"] and m.resources==meta["resources"]
            and list(m.checkpoints)==meta["checkpoint_steps"],"统一项目、物理场或资源与生成候选不符")
    return m,m.coupler(pin)


def publish(path, *, sequence=None):
    path = Path(path).resolve(strict=True)
    c = models.compile_document(project.read_project(path),path.parent)
    if c.doc["mode"] in project.STRUCTURE_MODES:
        draft = models.thermal_stage(c,path) if sequence is None else sequence
        c = models.compile_document(draft,path.parent)
    model = c.model
    require(c.doc["mode"] in {"DEPOSITION_THERMAL","THERMAL_CURE","COUPLED"},
            "原生热阶段模式不正确")
    if any(m.kind=="release" for m in model.process.motions):
        require(model.doc.get("sequence",{}).get("structural_mode") in project.STRUCTURE_MODES,
                "释放事件必须属于顺序结构计算")
    base,kernel = native.kernel()
    code = code_inventory(kernel)
    document = native.snapshot(model)
    fingerprint = project.identity({"snapshot":document,"code":code})[:12].lower()
    case = f"{PREFIX}{document['project_id']}_{fingerprint}"
    root = smp.CANDIDATES/case
    if root.exists():
        verify(root)
        return root
    decks = stable.compiled_decks(model)
    deck_audit = audit(model,decks)
    resources = budget(model,decks)
    space = retention.disk_warning(resources,model.resources)
    require(shutil.disk_usage(smp.CANDIDATES).free > resources["conditional_working_estimate_bytes"],
            "可用磁盘空间不足以生成独立参考和签名候选")
    with staging("thermal") as stage:
        project.write_exclusive(stage/native.MODEL,document)
        payload = model.inputs()
        path_input = stage/"PROCESS_INPUT.json"
        project.write_exclusive(path_input,payload)
        process_pin = sha_file(path_input)
        mesh = stage/"NATIVE_MESH.json"
        project.write_exclusive(mesh,{key:payload["process"][key] for key in ("nodes","connectivity_1_based","mesh_sha256")})
        (stage/"atomic_ack.py").write_bytes((base/"atomic_ack.py").read_bytes())
        (stage/"config").mkdir()
        (stage/"config/ack_case.toml").write_text(f"[numerical]\nmax_steps = {model.steps}\n",encoding="ascii")
        for filename,body in scripts(base,kernel,sha_file(mesh)).items():
            compile(body,filename,"exec")
            (stage/filename).write_text(body,encoding="utf-8",newline="\n")
        thermal = stage/"thermal"
        thermal.mkdir()
        for name,lines in decks.items():
            save_lines(thermal/name,lines)
        project.write_exclusive(thermal/"STEP_EQUIVALENCE.json",model.rows())
        notes = reference.build(model,stage,process_pin,code)
        project.write_exclusive(stage/native.REVIEW,notes | {"plan":models.plan(c),"space":space})
        live = runtime_inputs.pins(base,kernel)
        live.update({str(PROJECT/name):hash_value for name,hash_value in code.items()})
        live.update({item["path"]:item["sha256"] for item in document["baseline_evidence"]})
        for card in document["materials"]:
            fit = card.get("cure",{}).get("law",{}).get("fit",{})
            for item in [card.get("thermal_table_evidence"),*fit.values()]:
                if isinstance(item,dict) and {"path","sha256"}<=item.keys():
                    q = Path(item["path"])
                    require(q.is_absolute() and q.drive.upper()==__import__("ansys_simulation_agent.portable",fromlist=["DRIVE"]).DRIVE,"材料原始来源请使用 工作区所在卷路径")
                    live[str(q)] = verified_sha(q,item["sha256"])
        meta = identity(case,STATUS,POLICY) | {"engineering_policy":smp.POLICY,
            "closeout_policy":production_closeout.POLICY,"resources":model.resources,
            "resource_estimate":resources,"storage_class":resources["storage_class"],
            "backend":model.backend,"mode":model.doc["mode"],"expected_solves":model.steps,
            "window":{"first":1,"last":model.steps,"global_steps":model.steps},
            "master":"run.inp","compact":True,"resume":None,"checkpoint_steps":list(model.checkpoints),
            "retention":retention.policy(document,model.process),
            "model":{"payload_sha256":process_pin,"project_sha256":project.identity(document),
                     "mesh_sha256":model.definition.fingerprint()},
            "coordinate_text_roundtrip":track_release.coordinate_evidence(model,decks["model.inp"]),
            "science_limits":native_model.LIMITS,"require_feedback_signal":notes["resolved_feedback_signal_required"],
            "native_preflight_reference":runtime_inputs.readback(),"runtime_inputs":live,"code":code,
            "reference_files":reference.sizes(model),
            "reference_alpha_element_offsets":np.flatnonzero(model.reactive_cells).tolist(),"deck_audit":deck_audit}
        load_model(stage,meta)
        commit(stage,root,meta,live)
    verify(root)
    return root


def verify(path):
    root = project_path(path)
    meta = verify_inventory(root)
    require(root.name.startswith(PREFIX) and meta["status"]==STATUS and meta["process_policy"]==POLICY
            and meta["engineering_policy"]==smp.POLICY and meta["closeout_policy"]==production_closeout.POLICY
            and meta["science_limits"]==native_model.LIMITS
            and meta["native_preflight_reference"]==runtime_inputs.readback()
            and meta["window"]=={"first":1,"last":meta["expected_solves"],"global_steps":meta["expected_solves"]},
            "原生启动和科学协议与 V1.4 热阶段不同")
    model,_ = load_model(root,meta)
    decks = stable.compiled_decks(model)
    require({p.name for p in (root/"thermal").glob("*.inp")} == set(decks)
            and all((root/"thermal"/name).read_text("ascii").splitlines()==lines for name,lines in decks.items())
            and project.encoded(model.rows())==(root/"thermal/STEP_EQUIVALENCE.json").read_bytes()
            and audit(model,decks)==meta["deck_audit"] and budget(model,decks)==meta["resource_estimate"]
            and reference.sizes(model)==meta["reference_files"]
            and np.array_equal(np.flatnonzero(model.reactive_cells),meta["reference_alpha_element_offsets"]),
            "APDL 命令、分析阶段或资源超出签名")
    require(project.load_json(root/"SINGLE_RUN_REQUEST.json")["standalone_approval_json"]==native_release.approval(root,meta),
            "审批对象不一致")
    return meta


def entry(root,options=None,*,verify_candidate=verify):
    cli = argparse.ArgumentParser(description=__doc__)
    choice = cli.add_mutually_exclusive_group(required=True)
    choice.add_argument("--plan",action="store_true")
    choice.add_argument("--native-coupled",action="store_true")
    for key in ("approval-file","approval-sha256","evidence-root"):
        cli.add_argument("--"+key)
    args=cli.parse_args(options)
    root=project_path(root)
    body=verify_candidate(root)
    if args.plan:
        print(project.encoded(project.load_json(root/"SINGLE_RUN_REQUEST.json")).decode("utf-8"),end="")
        return 0
    smp.configure(root)
    grant=smp.approved_grant(root,body,args.approval_file,args.approval_sha256)
    require(args.evidence_root and grant.get("process_policy_approval")==body["process_policy"]
            and grant.get("production_closeout_policy")==body["closeout_policy"],"需要完整单次批准及工程策略")
    spec=importlib.util.spec_from_file_location("signed_wb14_thermal",root/native_release.ENGINE)
    engine=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    with smp.launch_lock():
        evidence=smp.Evidence(project_path(args.evidence_root))
        report=engine.run(root,body,grant,evidence)
        try:
            cleanup=result_cleanup.scratch(report,evidence,root)
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            cleanup={"status":"PRESERVED_SCRATCH_CHECK_FAILED","reason":str(error)}
        evidence.write_json("DETACHED_SCRATCH_RETENTION.json",cleanup)
    print(project.encoded(report).decode("utf-8"),end="")
    return 0 if report["status"]=="NATIVE_PROCESS_VERIFIED" else 2
