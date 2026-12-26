"""Publish substrate structure runs against their signed live dependencies."""

from pathlib import Path
import shutil
import sys

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase5_followup import coordinate_release
from ansys_simulation_agent.apdl_platform_phase6 import native_structure
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_workbench import project
from ansys_simulation_agent.apdl_workbench_v13 import runtime_inputs

from . import native_data, release, structure


PREFIX = structure.PREFIX + "live_"
POLICY = "WB14_STRUCTURE_SIGNED_LIVE_INPUTS_V1"
ENTRY = structure.ENTRY.replace("apdl_workbench_v14.structure import entry",
                                "apdl_workbench_v14.structure_live import entry")
ENGINE = native_structure.ENGINE
READER_FILES = ("atomic_ack.py", coordinate_release.WORKER)
MODEL_FILES = (structure.GRAPH, structure.PLAN, "REFERENCE.npz", "config/ack_case.toml")


def bind_engine(source):
    return coordinate_release.edit(source, (
        ("    import io_validation as baseline",
         "    import io_validation as baseline\n"
         "    from ansys_simulation_agent.apdl_workbench_v14.structure_live import audit"),
        ('baseline.joint_audit(evidence,"JOINT_PRELAUNCH_INTEGRITY.json")',
         'audit(root,release,evidence,"JOINT_PRELAUNCH_INTEGRITY.json")'),
        ('baseline.joint_audit(evidence,"JOINT_POSTRUN_INTEGRITY.json")',
         'audit(root,release,evidence,"JOINT_POSTRUN_INTEGRITY.json")'),
    ), ENGINE)


def audit(root, meta, evidence, name):
    for path, digest in meta["files"].items():
        if Path(path).is_relative_to(root):
            verified_sha(path, digest)
    runtime_inputs.audit(root, meta, evidence, name)


def request(root, meta):
    return structure.request(root, meta) | {"runtime_integrity_policy": POLICY,
        "revision_of": meta.get("revision_of"), "conditional_working_estimate_bytes": meta["conditional_working_estimate_bytes"]}


def seal(stage, root, scientific, paths, engine):
    paths = paths | runtime_inputs.license_inputs()
    config = storage.DEFAULT_STORAGE_CONFIG.resolve()
    paths[str(config)] = sha_file(config)
    for module in (sys.modules[__name__], structure, native_data, runtime_inputs, release):
        path = str(Path(module.__file__).resolve())
        paths.setdefault(path, sha_file(path))
    (stage/"batch_entry.py").write_text(ENTRY, encoding="ascii")
    (stage/ENGINE).write_bytes(bind_engine(engine))
    meta = scientific | release.identity(root.name, structure.STATUS, structure.POLICY) | {
        "runtime_integrity_policy": POLICY, "runtime_inputs": paths,
    }
    release.commit(stage, root, meta, paths, request=request)


def publish(source, *, steps=None, z_children=2):
    require(source.metadata["structure_input_ready"],"结构发布需要完整、可信已提交且安全关闭的原生热史")
    source_catalog = structure.previous.TEMPLATE
    manifest = source_catalog/"OFFLINE_RELEASE.json"
    verified_sha(manifest, structure.previous.TEMPLATE_SHA)
    base = project.load_json(manifest)
    originals = {name: source_catalog/name for name in (*READER_FILES, ENGINE)}
    paths = {path: pin for path, pin in base["files"].items() if Path(path).suffix.lower() in {".py",".exe",".dll",".pyd"}
             and not Path(path).is_relative_to(source_catalog)}
    paths[str(manifest)] = structure.previous.TEMPLATE_SHA
    for source_path in originals.values():
        paths[str(source_path)] = verified_sha(source_path, base["files"][str(source_path)])
    paths.update(source.structure_pins())
    paths[str(source.candidate/"OFFLINE_RELEASE.json")] = source.release_sha
    stamp = project.identity({"source":source.identity,"steps":steps,"z":z_children,"policy":sha_file(__file__),
                              "compiler":sha_file(structure.__file__)})[:12].lower()
    root = smp.CANDIDATES/(PREFIX+stamp)
    if not root.exists():
        with release.staging("structure_live") as stage:
            graph = structure.compile_events(source, stage/"structural", steps, z_children)
            count = graph["selected_native_events"]
            for name in MODEL_FILES[:-1]:
                (stage/"structural"/name).rename(stage/name)
            size = sum(path.stat().st_size for path in stage.rglob("*") if path.is_file())
            estimated = size+count*(8_388_608+graph["elements"]*12000+graph["nodes"]*2000)
            require(estimated<=native_structure.CAPS["working_bytes"],"结构事件的存储估计超出签名预算")
            for name in READER_FILES:
                shutil.copyfile(originals[name], stage/name)
            (stage/"config").mkdir()
            (stage/"config/ack_case.toml").write_text(f"[numerical]\nmax_steps = {count}\n",encoding="ascii")
            seal(stage, root, {"case":"workbench_v14_elastic_substrate","source_native_index_sha256":source.identity,
                "source_native_evidence":str(source.evidence),"expected_solves":count,"engineering_policy":smp.POLICY,
                "coordinate_policy":coordinate_release.POLICY,"source_acceptance_policy":structure.POLICY,
                "resources":native_structure.CAPS,"closeout_policy":structure.native_suite.policy(),"backend":base["backend"],
                "science_thresholds":structure.TOLERANCE,"master":structure.MASTER,"python":str(Path(sys.executable).resolve()),
                "conditional_working_estimate_bytes":estimated}, paths, originals[ENGINE].read_text("utf-8"))
    verify(root)
    return root


def revise(candidate, evidence):
    from .registry import registered_claim

    original, evidence = project_path(candidate), project_path(evidence)
    base = structure.verify(original)
    index, receipt = evidence/"NATIVE_EVIDENCE_SHA256_INDEX.json", evidence/"BATCH_NATIVE_RECEIPT.json"
    require(evidence.parent==smp.RUNS and evidence.name.startswith(original.name+"_")
            and not original.name.startswith(PREFIX) and registered_claim(original) is None,
            "修订需要尚未占用启动机会的原结构发布及其正式回执")
    pins = project.load_json(index)
    verified_sha(receipt, pins["files"][str(receipt)])
    blocked = project.load_json(receipt)
    trace = blocked.get("failures",{}).get("guard",{}).get("traceback", "")
    require(pins["status"]==blocked["status"]=="PRELAUNCH_BLOCKED" and blocked["claim"] is None
            and blocked["MAPDL_launch_attempts"]==blocked["MAPDL_launches"]==blocked["SOLVE_calls"]==0
            and "FileNotFoundError" in trace and "baseline.joint_audit" in trace,
            "原回执没有证明结构启动前因旧完整性清单缺文件受阻")
    release_path = original/"OFFLINE_RELEASE.json"
    revision = {"release_sha256":sha_file(release_path),"candidate":str(original),
                "prelaunch_index_sha256":sha_file(index),"prelaunch_receipt":str(receipt)}
    stamp = project.identity({"revision":revision,"policy":sha_file(__file__)})[:12].lower()
    root = smp.CANDIDATES/(PREFIX+stamp)
    if not root.exists():
        paths = {path:pin for path,pin in base["files"].items() if not Path(path).is_relative_to(original)}
        paths.update({str(release_path):revision["release_sha256"],str(index):revision["prelaunch_index_sha256"],
                      str(receipt):pins["files"][str(receipt)]})
        science = {key:value for key,value in base.items() if key!="files"} | {"revision_of":revision}
        with release.staging("structure_live") as stage:
            for folder in ("structural","config"):
                (stage/folder).mkdir()
            for name in (*MODEL_FILES,*READER_FILES):
                shutil.copyfile(original/name, stage/name)
            for path in (original/"structural").glob("*.inp"):
                shutil.copyfile(path, stage/"structural"/path.name)
            seal(stage, root, science, paths, (original/ENGINE).read_text("utf-8"))
    verify(root)
    return root


def verify(candidate):
    root = project_path(candidate)
    meta = structure.verify(root)
    require(root.name.startswith(PREFIX) and meta["runtime_integrity_policy"]==POLICY
            and meta["runtime_inputs"]=={name:pin for name,pin in meta["files"].items()
                                         if not Path(name).is_relative_to(root)},"结构运行依赖未完整签入")
    old = meta.get("revision_of")
    if old:
        original = project_path(old["candidate"])
        base = project.load_json(original/"OFFLINE_RELEASE.json")
        inputs = [root/n for n in (*MODEL_FILES,*READER_FILES)] + list((root/"structural").glob("*.inp"))
        require(all(base["files"].get(str(original/path.relative_to(root)))==meta["files"][str(path)] for path in inputs)
                and all(meta[k]==base[k] for k in ("source_native_index_sha256","resources","science_thresholds",
                                                  "backend","expected_solves","closeout_policy","coordinate_policy")),
                "结构修订的科学输入、来源或签名限制与原候选不同")
    return meta


def entry(path, options=None):
    verify(path)
    return structure.entry(path, options)
