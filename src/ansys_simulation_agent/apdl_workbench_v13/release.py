"""Signed substrate deposition using the existing variable-clock production runner."""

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
from ansys_simulation_agent.apdl_platform_phase5_followup.coordinate_identity import coordinate_proof
from ansys_simulation_agent.apdl_platform_production import production_closeout
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.surface import save_lines
from ansys_simulation_agent.apdl_workbench import native, project
from ansys_simulation_agent.apdl_workbench_v12 import laser_release

from . import thermal


PREFIX = "wb13_substrate_"
STATUS = "OFFLINE_PREPARED_WORKBENCH_SUBSTRATE_BATCH_SMP_PENDING"
POLICY = "WORKBENCH_SUBSTRATE_VARIABLE_CLOCK_SPARSE_POST_COMMIT_V1"
ENTRY = native.ENTRY.replace("apdl_workbench.native", "apdl_workbench_v13.release")
WORKER = native.WORKER


def follows(path):
    path = Path(path)
    return path.name.startswith(PREFIX) and (path/"OFFLINE_RELEASE.json").is_file()


def eligible(model):
    require(model.doc["mode"]=="DEPOSITION_THERMAL" and not model.doc.get("geometry_review",{}).get("unresolved"),
            "当前基板生产发布支持瞬态沉积纯热。结构和固化仍按各自验证通道执行")
    require(not any(m.kind=="release" for m in model.process.motions), "纯热生产入口不处理夹持释放")
    if model.doc["case_class"] != "validation":
        require(all(c["classification"]!="SYNTHETIC_BENCHMARK" for c in model.cards.values()),
                "标定和预测需要有来源的实际材料卡")


def resource_plan(model, decks, rows):
    n, e, s = model.mesh.node_count, len(model.conn), model.steps
    max_face = max(row["face_count"] for row in rows)
    # Estimate storage from the actual signed deck bytes, active field layout,
    # retained native pairs and rolling scratch. Runtime uses unchanged hard caps.
    deck_bytes = sum(sum(len(line)+1 for line in body) for body in decks.values())
    steps = s*(8192 + 180*n + 650*e + 100*max_face)
    pairs = len(model.checkpoints)*(8*1024**2 + 512*n + 2048*e + 512*max_face)
    scratch = 8*1024**3 if getattr(model,"production",False) else 384*1024**2
    # Pure-thermal raw vectors: T, LIVE, MAT, ESYS, HGEN, volume and
    # surface ID, rate and area. Add seed commands, per-frame states and
    # 128 KiB of per-step log/evidence overhead. The sampler enforces the
    # actual working-set bytes independently of this projection.
    if getattr(model,"production",False):
        steps = s*(28*(n+5*e+3*max_face)+80*n+100*e+128*1024)
    estimate = scratch + deck_bytes + steps + pairs
    require(estimate <= model.resources["working_bytes"], "签名前的磁盘估算超出工作数据上限，请调整检查点或分辨率")
    return {"nodes":n,"elements":e,"SOLVE":s,"deck_bytes":deck_bytes,"per_step_evidence_estimate_bytes":steps,
            "native_checkpoint_pairs":len(model.checkpoints),"checkpoint_budget_estimate_bytes":pairs,
            "solver_and_log_reserve_bytes":scratch,"conditional_working_estimate_bytes":estimate,
            "working_hard_cap_bytes":model.resources["working_bytes"],"memory_hard_cap_bytes":model.resources["owned_rss_bytes"],
            "wall_limit_s":model.resources["wall_seconds"],"resource_sample_deadline_s":model.resources["sample_freshness_seconds"],
            "storage_class":"standard" if estimate>project.GIB else "smoke",
            "basis":"Compiler bytes plus conservative field/checkpoint inventory and rolling reserve; no native runtime forecast"}


def coordinate_evidence(model, deck):
    nodes = [line.split(",")[1:] for line in deck if line.startswith("N,")]
    require([int(row[0]) for row in nodes]==model.definition.node_ids.tolist(),"APDL 节点编号与科学输入不一致")
    return coordinate_proof(model.definition.node_xyz_m,np.asarray([row[1:] for row in nodes],dtype=float))


def load_model(root, release):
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


def read_reference(root):
    return native.read_reference(root)


def engine_scripts(base, baseline, mesh_pin):
    scripts = native.generated_scripts(base,baseline,mesh_pin)
    scripts["batch_entry.py"] = ENTRY
    scripts[native_release.ENGINE] = native_release.substitute(scripts[native_release.ENGINE], ((
        "from ansys_simulation_agent.apdl_workbench.native import load_model, read_reference, WORKER",
        "from ansys_simulation_agent.apdl_workbench_v13.release import load_model, read_reference, WORKER"),),
        "substrate model adapter")
    # Keep the existing native SURF152 power check and use the signed bulk
    # temperature of each face. A warmer bottom bath gives negative film loss.
    scripts[native.WINDOW] = native_release.substitute(scripts[native.WINDOW], ((
        "temp[np.asarray(face.node_ids)-1].mean()-self.case.initial",
        "temp[np.asarray(face.node_ids)-1].mean()-self.case.surface_ambient(face)"),),"face bulk temperature")
    return scripts


def code_inventory(baseline):
    local = Path(__file__).resolve().parent
    v12 = Path(laser_release.__file__).resolve().parent
    paths = [local/item for item in ("__init__.py","recipe.py","mesh.py","thermal.py","release.py")]
    paths += [v12/item for item in ("__init__.py","beams.py","beam_projection.py","sparse_heat.py","model.py")]
    return baseline["code"] | native.reference_code() | {p.relative_to(PROJECT).as_posix():sha_file(p) for p in paths}


def verify(root):
    root = project_path(root)
    rel = project.load_json(root/"OFFLINE_RELEASE.json")
    require(root.parent==smp.CANDIDATES and root.name==rel["case_id"] and follows(root)
            and rel["status"]==STATUS and rel["scope"]==root.name.upper()+"_SINGLE_RUN"
            and rel["version"]==root.name.upper()+"_R1" and rel["engineering_policy"]==smp.POLICY
            and rel["process_policy"]==POLICY and rel["closeout_policy"]==production_closeout.POLICY
            and rel["science_limits"]==native_model.LIMITS and rel["MAPDL_launches"]==rel["SOLVE_calls"]==0
            and rel["window"]=={"first":1,"last":rel["expected_solves"],"global_steps":rel["expected_solves"]}
            and rel["compact"] is True and rel["master"]=="run.inp" and rel["resume"] is None,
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
            and commands==native_release.thermal_decks(m) and resource_plan(m,commands,rows)==rel["resource_estimate"]
            and coordinate_evidence(m,commands["model.inp"])==rel["coordinate_text_roundtrip"]
            and rel["storage_class"]==rel["resource_estimate"]["storage_class"],
            "资源、物理步或已签名 APDL 命令不一致")
    require(project.load_json(root/"SINGLE_RUN_REQUEST.json")["standalone_approval_json"]==native_release.approval(root,rel),
            "正式批准对象与发布不一致")
    return rel


def publish(path):
    path = Path(path).resolve(strict=True)
    compiled = thermal.compile_document(project.read_project(path),path.parent)
    model = compiled.model
    eligible(model)
    base, baseline = native.kernel()
    code = code_inventory(baseline)
    document = native.snapshot(model)
    fingerprint = project.identity({"project":document,"code":code})[:12].lower()
    case_id = f"{PREFIX}{document['project_id']}_{fingerprint}"
    root = smp.CANDIDATES/case_id
    if root.exists():
        verify(root)
        return root
    rows = model.rows()
    decks = native_release.thermal_decks(model)
    resource = resource_plan(model,decks,rows)
    stage = smp.CANDIDATES/f".wb13_stage_{uuid4().hex}"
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
        for name,body in engine_scripts(base,baseline,sha_file(mesh)).items():
            compile(body,name,"exec")
            (stage/name).write_text(body,encoding="utf-8",newline="\n")
        dest = stage/"thermal"
        dest.mkdir()
        for name,body in decks.items():
            save_lines(dest/name,body)
        project.write_exclusive(dest/"STEP_EQUIVALENCE.json",rows)
        fields,zero,review = native.independent_reference(model,process_pin,code)
        with (stage/"THERMAL_REFERENCE.npz").open("xb") as stream:
            np.savez_compressed(stream,temperature_K=fields["temperature_K"],alpha=fields["alpha"],
                                zero_temperature_K=zero["temperature_K"])
        project.write_exclusive(stage/native.REVIEW,review | {"independent_solver":"SPARSE_HEX8_BACKWARD_EULER",
            "thermal_contact":thermal.CONTACT,"bottom":model.layout.bottom,
            "mesh_time_and_source":thermal.plan(compiled)})
        pins = {name:pin for name,pin in baseline["files"].items()
                if not Path(name).is_relative_to(base) and Path(name).suffix.lower()!=".inp"}
        for name in ("atomic_ack.py", native_release.ENGINE, WORKER):
            pins[str(base/name)]=baseline["files"][str(base/name)]
        pins[str(base/"OFFLINE_RELEASE.json")]=native.KERNEL_RELEASE
        pins.update({str(PROJECT/name):pin for name,pin in code.items()})
        pins.update({item["path"]:item["sha256"] for item in document["baseline_evidence"]})
        pins.update({str(root/p.relative_to(stage)):sha_file(p) for p in stage.rglob("*") if p.is_file()})
        release = {"case_id":case_id,"version":case_id.upper()+"_R1","scope":case_id.upper()+"_SINGLE_RUN",
                   "status":STATUS,"engineering_policy":smp.POLICY,"process_policy":POLICY,
                   "closeout_policy":production_closeout.POLICY,"mode":document["mode"],"resources":model.resources,
                   "backend":model.backend,"expected_solves":model.steps,"MAPDL_launches":0,"SOLVE_calls":0,
                   "storage_class":resource["storage_class"],"resource_estimate":resource,
                   "coordinate_text_roundtrip":coordinate_evidence(model,decks["model.inp"]),
                   "compact":True,"resume":None,"master":"run.inp",
                   "window":{"first":1,"last":model.steps,"global_steps":model.steps},
                   "model":{"payload_sha256":process_pin,"project_sha256":project.identity(document),
                            "mesh_sha256":model.definition.fingerprint()},"checkpoint_steps":list(model.checkpoints),
                   "science_limits":native_model.LIMITS,"require_feedback_signal":False,
                   "native_preflight_reference":baseline["native_preflight_reference"],"code":code,"files":pins}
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
            require(stage.resolve().parent==smp.CANDIDATES.resolve() and stage.name.startswith(".wb13_stage_"),
                    "候选临时目录位置不符")
            shutil.rmtree(stage)
    verify(root)
    return root


def status(root):
    """Extend the status view to signed windows with four-digit step labels."""
    state = native.status(root)
    if not state.get("work") or state["expected_solves"]<=999:
        return state
    work = Path(state["work"])
    if (work/"joint_commit1000.json").is_file():
        step = max(int(p.stem.removeprefix("joint_commit")) for p in work.glob("joint_commit[0-9][0-9][0-9][0-9].json"))
        commit = project.load_json(work/f"joint_commit{step}.json")
        require(commit["creator_release_sha256"]==sha_file(Path(root)/"OFFLINE_RELEASE.json")
                and commit["status"]=="POST_ACK_COMMITTED" and commit["physical_step"]==step,
                "长程状态提交不属于当前候选")
        state.update(committed_POST=step,physical_time_s=commit["physical_time_s"],
                     remaining_physical_steps=state["expected_solves"]-step)
    return state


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
        require(grant.get("process_policy_approval")==POLICY and
                grant.get("production_closeout_policy")==rel["closeout_policy"], "作者授权未绑定执行政策")
        spec = importlib.util.spec_from_file_location("signed_substrate_process",root/native_release.ENGINE)
        engine = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(engine)
        with smp.launch_lock():
            body = engine.run(root,rel,grant,smp.Evidence(project_path(parsed.evidence_root)))
    print(project.encoded(body).decode("utf-8"),end="")
    return 0 if parsed.plan or body["status"]=="NATIVE_PROCESS_VERIFIED" else 2
