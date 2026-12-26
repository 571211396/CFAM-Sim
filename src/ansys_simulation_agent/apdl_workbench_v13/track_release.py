"""Publish editable substrate projects to the guarded variable-clock runner."""

import argparse
from hashlib import sha256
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

from . import parametric, release as legacy, result_cleanup, retention, runtime_inputs, thermal_tracks as thermal
from .release import coordinate_evidence, read_reference, resource_plan


PREFIX = "wb13_substrate_v3_"
PRODUCTION_PREFIX = "wb13_substrate_prod_"
STATUS = "OFFLINE_PREPARED_WORKBENCH_SUBSTRATE_BATCH_SMP_PENDING"
POLICY = "WORKBENCH_SUBSTRATE_VARIABLE_CLOCK_SPARSE_POST_COMMIT_V3"
PRODUCTION_POLICY = "WORKBENCH_SUBSTRATE_PRODUCTION_ROLLING_SPARSE_POST_COMMIT_V1"
ENTRY = native.ENTRY.replace("apdl_workbench.native", "apdl_workbench_v13.track_release")
PRODUCTION_ENTRY = ENTRY.replace("import sys\n", "import os\nimport sys\nos.environ['OPENBLAS_NUM_THREADS'] = '1'\n")
WORKER = native.WORKER


follows = legacy.follows


def is_revised(path):
    return Path(path).name.startswith((PREFIX,PRODUCTION_PREFIX,"wb13_substrate_v2_"))


def is_retired(path):
    root = Path(path)
    return follows(root) and not root.name.startswith((PREFIX,PRODUCTION_PREFIX)) and not (root/"thermal/run.inp").is_file()


def eligible(model):
    require(model.doc[thermal.recipe.KEY]["schema"] == parametric.SCHEMA
            and model.doc["mode"] in thermal.NATIVE_MODES and not model.doc.get("geometry_review",{}).get("unresolved"),
            "请选择基板纯热、单向固化或显式热反馈。顺序结构先建立热学阶段")
    require(not model.doc["solver"].get("independent_refinement",False),"独立细化参考只能离线计算")
    if any(m.kind=="release" for m in model.process.motions):
        require(model.doc.get("sequence",{}).get("structural_mode") in project.STRUCTURE_MODES,
                "夹持释放须由声明的顺序结构项目传递")
    if model.doc["case_class"] != "validation":
        require(all(c["classification"]!="SYNTHETIC_BENCHMARK" for c in model.cards.values()),
                "标定和预测需要有来源的实际材料卡")


def load_model(root, release):
    if release["process_policy"] == legacy.POLICY:
        return legacy.load_model(root,release)
    m = thermal.compile_document(project.read_project(root/native.MODEL),root).model
    eligible(m)
    path = root/"PROCESS_INPUT.json"
    pin = verified_sha(path,release["model"]["payload_sha256"])
    require(project.identity(m.doc)==release["model"]["project_sha256"]
            and project.encoded(m.inputs())==path.read_bytes() and m.steps==release["expected_solves"]
            and list(m.checkpoints)==release["checkpoint_steps"] and m.resources==release["resources"]
            and m.backend==release["backend"] and m.definition.fingerprint()==release["model"]["mesh_sha256"],
            "签名项目的网格、物理输入或资源发生变化")
    return m,m.coupler(pin)


def read_signed_reference(root):
    from .production_model import REFERENCE

    path = root/REFERENCE
    if not path.is_file():
        return read_reference(root)
    from ansys_simulation_agent.apdl_platform_smp.evidence import read_json

    released = read_json(root/"OFFLINE_RELEASE.json")
    temperature = np.load(path,allow_pickle=False,mmap_mode="r")
    n = released["resource_estimate"]["nodes"]
    solids = released["resource_estimate"]["elements"]
    require(temperature.dtype==np.dtype("<f8") and temperature.shape==(released["window"]["global_steps"],n),
            "磁盘映射的独立温度参考与签名网格及物理时钟不一致")
    return {"temperature_K":temperature,"zero_temperature_K":temperature,
            "alpha":np.broadcast_to(np.nan,(len(temperature),solids,8))}


def engine_scripts(base, baseline, mesh_pin, production=False):
    scripts = legacy.engine_scripts(base,baseline,mesh_pin)
    scripts["batch_entry.py"] = ENTRY
    scripts[native_release.ENGINE] = native_release.substitute(scripts[native_release.ENGINE], ((
        "from ansys_simulation_agent.apdl_workbench_v13.release import load_model, read_reference, WORKER",
        "from ansys_simulation_agent.apdl_workbench_v13.track_release import load_model, read_reference, WORKER"),),
        "editable substrate model adapter")
    scripts[native_release.ENGINE] = runtime_inputs.bind_engine(scripts[native_release.ENGINE])
    if production:
        scripts["batch_entry.py"] = PRODUCTION_ENTRY
        scripts[native_release.ENGINE] = native_release.substitute(scripts[native_release.ENGINE], (
            ("from signed_workbench_window import ProcessWindow",
             "from ansys_simulation_agent.apdl_workbench_v13.production_runtime import Monitor as TimedMonitor, window as ProcessWindow, locked_reference"),
            ("                operator = ProcessWindow(",
             "                verified_reference = leases.enter_context(locked_reference(root, release))\n"
             "                operator = ProcessWindow("),
            ("coupler, contract, read_reference(root))","coupler, contract, verified_reference)"),
            ('                report["peak_controlled_bytes"] = monitor.peak_bytes',
             '                report["peak_controlled_bytes"] = monitor.peak_bytes\n'
             '                report["observed_job_rss_peak_bytes"] = monitor.peak_job_rss\n'
             '                report["observed_controller_rss_peak_bytes"] = monitor.peak_controller_rss\n'
             '                report["maximum_completed_resource_sample_s"] = monitor.longest_snapshot_s\n'
             '                if monitor.launched is not None:\n'
             '                    report["native_window_elapsed_s"] = time.monotonic() - monitor.launched'),
        ),"滚动结果和原生表面身份审查")
        scripts[WORKER] = native_release.substitute(scripts[WORKER], ((
            "from ansys_simulation_agent.apdl_platform_phase6.native_release import process_mesh_proof",
            "from ansys_simulation_agent.apdl_workbench_v13.production_runtime import mesh_proof as process_mesh_proof"),),
            "DPF 批量节点坐标及实体连接")
    scripts[native.WINDOW] = native_release.substitute(scripts[native.WINDOW], (
        ("from ansys_simulation_agent.apdl_platform_phase6.native_model import LIMITS",
         "from ansys_simulation_agent.apdl_platform_phase6.native_model import LIMITS\n"
         "from ansys_simulation_agent.apdl_workbench_v13.thermal_tracks import initialize_hgen"),
        ('            f"hgen{tag}.inp":commands,', '            f"hgen{tag}.inp":initialize_hgen(commands),'),
    ), "explicit solid HGEN zero slots")
    return scripts


def code_inventory(baseline):
    local = Path(__file__).resolve().parent
    files = ("parametric.py", "track_mesh.py", "thermal_tracks.py", "track_release.py",
             "retention.py", "runtime_inputs.py", "result_cleanup.py",
             "production_geometry.py","production_model.py","production_runtime.py",
             "production_recovery.py","production_study.py")
    return legacy.code_inventory(baseline) | {
        (local/name).relative_to(PROJECT).as_posix():sha_file(local/name) for name in files}


def verify(root):
    if Path(root).name.startswith("wb13_substrate_replay_"):
        from .production_recovery import verify as verify_replay
        return verify_replay(root)
    require(not is_retired(root), "历史测试候选已退役。请使用保留的项目配置重新编译和发布")
    if not Path(root).name.startswith((PREFIX,PRODUCTION_PREFIX)):
        return legacy.verify(root)
    root = project_path(root)
    rel = project.load_json(root/"OFFLINE_RELEASE.json")
    production = root.name.startswith(PRODUCTION_PREFIX)
    require(root.parent==smp.CANDIDATES and root.name==rel["case_id"] and follows(root)
            and rel["status"]==STATUS and rel["scope"]==root.name.upper()+"_SINGLE_RUN"
            and rel["version"]==root.name.upper()+"_R1" and rel["engineering_policy"]==smp.POLICY
            and rel["process_policy"]==(PRODUCTION_POLICY if production else POLICY)
            and rel["closeout_policy"]==production_closeout.POLICY
            and rel["science_limits"]==native_model.LIMITS and rel["MAPDL_launches"]==rel["SOLVE_calls"]==0
            and rel["window"]=={"first":1,"last":rel["expected_solves"],"global_steps":rel["expected_solves"]}
            and rel["compact"] is True and rel["master"]=="run.inp" and rel["resume"] is None
            and rel["native_preflight_reference"] == runtime_inputs.readback(),
            "该目录不是签名基板打印候选")
    covered = {Path(name) for name in rel["files"] if Path(name).is_relative_to(root)}
    require(covered|{root/"OFFLINE_RELEASE.json",root/"SINGLE_RUN_REQUEST.json"}==
            {p for p in root.rglob("*") if p.is_file()}, "候选文件清单发生变化")
    for path,pin in rel["files"].items():
        verified_sha(Path(path),pin)
    m,_ = load_model(root,rel)
    commands = {p.name:p.read_text("ascii").splitlines() for p in (root/"thermal").glob("*.inp")}
    count = sum(lines.count("SOLVE") for lines in commands.values())
    rows = project.load_json(root/"thermal/STEP_EQUIVALENCE.json")
    require(count == m.steps and commands["run.inp"][-1]=="/EXIT,NOSAVE"
            and project.encoded(rows)==project.encoded(m.rows())
            and production==getattr(m,"production",False)
            and commands==thermal.decks_for(m) and resource_plan(m,commands,rows)==rel["resource_estimate"]
            and coordinate_evidence(m,commands["model.inp"])==rel["coordinate_text_roundtrip"]
            and rel["storage_class"]==rel["resource_estimate"]["storage_class"]
            and rel["retention"] == retention.policy(m.doc,m.process),
            "资源、物理步或已签名 APDL 命令不一致")
    if production:
        read_signed_reference(root)
        from .production_model import audit_decks
        require(audit_decks(m,commands)==rel["deck_audit"],"逐步 APDL 活动域及面载荷核验变化")
    require(project.load_json(root/"SINGLE_RUN_REQUEST.json")["standalone_approval_json"]==native_release.approval(root,rel),
            "正式批准对象与发布不一致")
    return rel


def publish(path):
    path = Path(path).resolve(strict=True)
    compiled = thermal.compile_document(parametric.upgrade(project.read_project(path)),path.parent)
    model = compiled.model
    production = getattr(model,"production",False)
    eligible(model)
    base, baseline = native.kernel()
    code = code_inventory(baseline)
    document = native.snapshot(model)
    fingerprint = project.identity({"project":document,"code":code})[:12].lower()
    saved = retention.policy(document,model.process)
    prefix = PRODUCTION_PREFIX if production else PREFIX
    case_id = f"{prefix}{saved['profile'].lower()}_{document['project_id']}_{fingerprint}"
    root = smp.CANDIDATES/case_id
    if root.exists():
        verify(root)
        return root
    rows = model.rows()
    decks = thermal.decks_for(model)
    audit = None
    if production:
        from .production_model import audit_decks
        audit = audit_decks(model,decks)
    resource = resource_plan(model,decks,rows)
    stage = smp.CANDIDATES/f".wb13_v3_stage_{uuid4().hex}"
    stage.mkdir()
    try:
        project.write_exclusive(stage/native.MODEL,document)
        source = stage/"PROCESS_INPUT.json"
        process = model.inputs()
        project.write_exclusive(source,process)
        process_pin = sha_file(source)
        mesh = stage/"NATIVE_MESH.json"
        project.write_exclusive(mesh,{key:process["process"][key] for key in ("nodes","connectivity_1_based","mesh_sha256")})
        (stage/"atomic_ack.py").write_bytes((base/"atomic_ack.py").read_bytes())
        (stage/"config").mkdir()
        (stage/"config/ack_case.toml").write_text(f"[numerical]\nmax_steps = {model.steps}\n",encoding="ascii")
        for name,body in engine_scripts(base,baseline,sha_file(mesh),production).items():
            compile(body,name,"exec")
            (stage/name).write_text(body,encoding="utf-8",newline="\n")
        dest = stage/"thermal"
        dest.mkdir()
        for name,body in decks.items():
            save_lines(dest/name,body)
        project.write_exclusive(dest/"STEP_EQUIVALENCE.json",rows)
        if production:
            from .production_model import reference

            review = reference(model,stage) | {"resolved_feedback_signal_required":False,
                                              "compare_every_accepted_step":True}
        else:
            fields,zero,review = native.independent_reference(model,process_pin,code)
            with (stage/"THERMAL_REFERENCE.npz").open("xb") as stream:
                np.savez_compressed(stream,temperature_K=fields["temperature_K"],alpha=fields["alpha"],
                                    zero_temperature_K=zero["temperature_K"])
        project.write_exclusive(stage/native.REVIEW,review | {"independent_solver":review["source"],
            "thermal_contact":thermal.thermal.CONTACT,"bottom":model.layout.bottom,
            "mesh_time_and_source":thermal.plan(compiled)})
        live = runtime_inputs.pins(base,baseline)
        live.update({str(PROJECT/name):pin for name,pin in code.items()})
        live.update({item["path"]:item["sha256"] for item in document["baseline_evidence"]})
        pins = dict(live)
        pins.update({str(root/p.relative_to(stage)):sha_file(p) for p in stage.rglob("*") if p.is_file()})
        release = {"case_id":case_id,"version":case_id.upper()+"_R1","scope":case_id.upper()+"_SINGLE_RUN",
                   "status":STATUS,"engineering_policy":smp.POLICY,
                   "process_policy":PRODUCTION_POLICY if production else POLICY,
                   "closeout_policy":production_closeout.POLICY,"mode":document["mode"],"resources":model.resources,
                   "backend":model.backend,"expected_solves":model.steps,"MAPDL_launches":0,"SOLVE_calls":0,
                   "storage_class":resource["storage_class"],"resource_estimate":resource,
                   "coordinate_text_roundtrip":coordinate_evidence(model,decks["model.inp"]),
                   "compact":True,"resume":None,"master":"run.inp",
                   "window":{"first":1,"last":model.steps,"global_steps":model.steps},
                   "model":{"payload_sha256":process_pin,"project_sha256":project.identity(document),
                            "mesh_sha256":model.definition.fingerprint()},"checkpoint_steps":list(model.checkpoints),
                   "science_limits":native_model.LIMITS,"require_feedback_signal":review["resolved_feedback_signal_required"],
                   "native_preflight_reference":runtime_inputs.readback(),"runtime_inputs":live,
                   "retention":saved,"code":code,"files":pins}
        if production:
            release["deck_audit"] = audit
        project.write_exclusive(stage/"OFFLINE_RELEASE.json",release)
        request = native_release.request(stage,release) | {"candidate":str(root),"entry":str(root/"batch_entry.py"),
                    "release":str(root/"OFFLINE_RELEASE.json"),"reference":str(root/native.REVIEW),"budget":resource}
        project.write_exclusive(stage/"SINGLE_RUN_REQUEST.json",request)
        for name,pin in pins.items():
            p = Path(name)
            verified_sha(stage/p.relative_to(root) if p.is_relative_to(root) else p,pin)
        load_model(stage,release)
        stage.rename(root)
    finally:
        if stage.exists():
            require(stage.resolve().parent==smp.CANDIDATES.resolve() and stage.name.startswith(".wb13_v3_stage_"),
                    "候选临时目录位置不符")
            shutil.rmtree(stage)
    verify(root)
    return root


def status(root):
    if not is_retired(root):
        state = legacy.status(root)
        if state.get("evidence") and (Path(state["evidence"])/result_cleanup.RECORD).is_file():
            state["result_storage"] = project.load_json(Path(state["evidence"])/result_cleanup.RECORD)["status"]
        return state
    root = project_path(root)
    rel = project.load_json(root/"OFFLINE_RELEASE.json")
    digest = sha_file(root/"OFFLINE_RELEASE.json")
    claim = smp.CLAIMS/(sha256(f"{rel['scope']}:{digest}".encode("ascii")).hexdigest().upper()+".json")
    return {"task": rel["case_id"], "engineering": "RETIRED_TEST_EVIDENCE", "committed_POST": None,
            "scope": rel["scope"], "release_sha256": digest, "start_occupied": claim.is_file(),
            "original_request": str(root/"SINGLE_RUN_REQUEST.json"),
            "detail": "保留原发布及批准证据。历史测试生成文件已清理，原候选停止使用"}


def run_argv(candidate, grant, digest, evidence):
    root = project_path(candidate)
    verify(root)
    require(grant and digest and evidence, "需提供作者独立批准记录、SHA 和新证据目录")
    return [sys.executable,"-I","-B","-X","utf8",str(root/"batch_entry.py"),"--native-coupled",
            "--approval-file",str(project_path(grant)),"--approval-sha256",digest,"--evidence-root",str(project_path(evidence))]


def entry(root, options=None):
    args = argparse.ArgumentParser(description=__doc__)
    choice = args.add_mutually_exclusive_group(required=True)
    choice.add_argument("--plan",action="store_true")
    choice.add_argument("--native-coupled",action="store_true")
    for field in ("approval-file","approval-sha256","evidence-root"):
        args.add_argument("--"+field)
    parsed = args.parse_args(options)
    root = project_path(root)
    rel = verify(root)
    if parsed.plan:
        body = project.load_json(root/"SINGLE_RUN_REQUEST.json")
    else:
        require(parsed.evidence_root,"需要单次原生证据目录")
        smp.configure(root)
        grant = smp.approved_grant(root,rel,parsed.approval_file,parsed.approval_sha256)
        require(grant.get("process_policy_approval")==rel["process_policy"] and
                grant.get("production_closeout_policy")==rel["closeout_policy"], "作者授权未绑定执行政策")
        spec = importlib.util.spec_from_file_location("signed_substrate_process",root/native_release.ENGINE)
        engine = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(engine)
        with smp.launch_lock():
            evidence = smp.Evidence(project_path(parsed.evidence_root))
            body = engine.run(root,rel,grant,evidence)
            try:
                cleanup = result_cleanup.scratch(body,evidence,root)
            except (OSError, ValueError, RuntimeError, KeyError) as error:
                cleanup = {"status":"PRESERVED_SCRATCH_CHECK_FAILED","reason":str(error)}
            evidence.write_json("DETACHED_SCRATCH_RETENTION.json",cleanup)
    print(project.encoded(body).decode("utf-8"),end="")
    return 0 if parsed.plan or body["status"]=="NATIVE_PROCESS_VERIFIED" else 2
