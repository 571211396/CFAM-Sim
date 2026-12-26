"""Publish new radiative substrate projects with the validated nodal SURF152 reference."""

from pathlib import Path
import shutil

import numpy as np

from ansys_simulation_agent.apdl_platform.paths import PROJECT, project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase6 import native_model, native_release
from ansys_simulation_agent.apdl_platform_production import production_closeout
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.surface import save_lines
from ansys_simulation_agent.apdl_workbench import native, project
from ansys_simulation_agent.apdl_workbench_v13 import production_model, retention, runtime_inputs, track_release

from . import model, radiation_revision, reference, release, surf152_reference


PREFIX = "wb14_nodal_film_"
POLICY = radiation_revision.POLICY
ENTRY = release.ENTRY.replace("apdl_workbench_v14.release", "apdl_workbench_v14.thermal_publication")
WORKER = release.WORKER


def load_model(root, meta):
    thermal, coupler = release.load_model(root, meta)
    return surf152_reference.bind(thermal), coupler


def scripts(base, kernel, mesh_pin):
    bodies = release.scripts(base, kernel, mesh_pin)
    bodies["batch_entry.py"] = ENTRY
    bodies[native_release.ENGINE] = radiation_revision.adapt_engine(bodies[native_release.ENGINE]).replace(
        "apdl_workbench_v14.radiation_revision import load_model, WORKER",
        "apdl_workbench_v14.thermal_publication import load_model, WORKER",
    )
    return bodies


def plan(compiled):
    summary = model.plan(compiled)
    if compiled.model.radiation is not None:
        summary["independent_reference"] = surf152_reference.METHOD
    return summary


def build(path, output):
    report = model.build(path, output)
    if report["radiation"]["enabled"]:
        report["independent_reference"] = surf152_reference.METHOD
        folder = Path(report["build"])
        update = folder / "PLAN.new.json"
        project.write_exclusive(update, report)
        update.replace(folder / "PLAN.json")
    return report


def publish(path):
    path = Path(path).resolve(strict=True)
    compiled = model.compile_document(project.read_project(path), path.parent)
    if compiled.model.radiation is None:
        return release.publish(path)
    if compiled.doc["mode"] in project.STRUCTURE_MODES:
        compiled = model.compile_document(model.thermal_stage(compiled, path), path.parent)
    thermal = surf152_reference.bind(compiled.model)
    require(not any(segment.kind == "release" for segment in thermal.process.motions)
            or thermal.doc.get("sequence", {}).get("structural_mode") in project.STRUCTURE_MODES,
            "释放事件必须属于顺序结构计算")
    base, kernel = native.kernel()
    source = (Path(__file__), Path(radiation_revision.__file__), Path(surf152_reference.__file__))
    code = release.code_inventory(kernel) | {p.relative_to(PROJECT).as_posix(): sha_file(p) for p in source}
    doc = native.snapshot(thermal)
    stamp = project.identity({"snapshot": doc, "code": code})[:12].lower()
    case = f"{PREFIX}{doc['project_id']}_{stamp}"
    root = smp.CANDIDATES / case
    if root.exists():
        verify(root)
        return root

    decks = production_model.compiled_decks(thermal)
    deck_audit = release.audit(thermal, decks)
    estimate = release.budget(thermal, decks)
    space = retention.disk_warning(estimate, thermal.resources)
    require(shutil.disk_usage(smp.CANDIDATES).free > estimate["conditional_working_estimate_bytes"],
            "生成独立参考和签名候选所需空间不足")
    with release.staging("nodal_film") as stage:
        project.write_exclusive(stage / native.MODEL, doc)
        payload = thermal.inputs()
        path_input = stage / "PROCESS_INPUT.json"
        project.write_exclusive(path_input, payload)
        process_pin = sha_file(path_input)
        mesh = stage / "NATIVE_MESH.json"
        project.write_exclusive(mesh, {k: payload["process"][k] for k in ("nodes", "connectivity_1_based", "mesh_sha256")})
        (stage / "atomic_ack.py").write_bytes((base / "atomic_ack.py").read_bytes())
        (stage / "config").mkdir()
        (stage / "config/ack_case.toml").write_text(f"[numerical]\nmax_steps = {thermal.steps}\n", encoding="ascii")
        for name, body in scripts(base, kernel, sha_file(mesh)).items():
            compile(body, name, "exec")
            (stage / name).write_text(body, encoding="utf-8", newline="\n")
        folder = stage / "thermal"
        folder.mkdir()
        for name, commands in decks.items():
            save_lines(folder / name, commands)
        project.write_exclusive(folder / "STEP_EQUIVALENCE.json", thermal.rows())
        notes = reference.build(thermal, stage, process_pin, code)
        project.write_exclusive(stage / native.REVIEW, notes | {"plan": plan(compiled), "space": space,
                                "surface_reference_method": surf152_reference.METHOD})
        runtime = runtime_inputs.pins(base, kernel)
        runtime.update({str(PROJECT / name): digest for name, digest in code.items()})
        runtime.update({record["path"]: record["sha256"] for record in doc["baseline_evidence"]})
        for card in doc["materials"]:
            fit = card.get("cure", {}).get("law", {}).get("fit", {})
            for record in [card.get("thermal_table_evidence"), *fit.values()]:
                if isinstance(record, dict) and {"path", "sha256"} <= record.keys():
                    p = Path(record["path"])
                    require(p.is_absolute() and p.drive.upper() == __import__("ansys_simulation_agent.portable",fromlist=["DRIVE"]).DRIVE, "材料原始来源请使用 工作区所在卷路径")
                    runtime[str(p)] = verified_sha(p, record["sha256"])
        meta = release.identity(case, release.STATUS, POLICY) | {
            "engineering_policy": smp.POLICY, "closeout_policy": production_closeout.POLICY,
            "resources": thermal.resources, "resource_estimate": estimate, "storage_class": estimate["storage_class"],
            "backend": thermal.backend, "mode": thermal.doc["mode"], "expected_solves": thermal.steps,
            "window": {"first": 1, "last": thermal.steps, "global_steps": thermal.steps},
            "master": "run.inp", "compact": True, "resume": None, "checkpoint_steps": list(thermal.checkpoints),
            "retention": retention.policy(doc, thermal.process),
            "model": {"payload_sha256": process_pin, "project_sha256": project.identity(doc),
                      "mesh_sha256": thermal.definition.fingerprint()},
            "coordinate_text_roundtrip": track_release.coordinate_evidence(thermal, decks["model.inp"]),
            "surface_reference_method": surf152_reference.METHOD, "science_limits": native_model.LIMITS,
            "require_feedback_signal": notes["resolved_feedback_signal_required"],
            "native_preflight_reference": runtime_inputs.readback(), "runtime_inputs": runtime, "code": code,
            "reference_files": reference.sizes(thermal),
            "reference_alpha_element_offsets": np.flatnonzero(thermal.reactive_cells).tolist(), "deck_audit": deck_audit,
        }
        load_model(stage, meta)
        release.commit(stage, root, meta, runtime)
    verify(root)
    return root


def verify(path):
    root = project_path(path)
    meta = release.verify_inventory(root)
    count = meta["expected_solves"]
    require(root.name.startswith(PREFIX) and meta["status"] == release.STATUS and meta["process_policy"] == POLICY
            and meta["engineering_policy"] == smp.POLICY and meta["closeout_policy"] == production_closeout.POLICY
            and meta["surface_reference_method"] == surf152_reference.METHOD and meta["science_limits"] == native_model.LIMITS
            and meta["native_preflight_reference"] == runtime_inputs.readback()
            and meta["window"] == {"first": 1, "last": count, "global_steps": count}, "辐射热阶段签名协议不一致")
    thermal, _ = load_model(root, meta)
    decks = production_model.compiled_decks(thermal)
    folder = root / "thermal"
    require({p.name for p in folder.glob("*.inp")} == set(decks)
            and all((folder / name).read_text("ascii").splitlines() == commands for name, commands in decks.items())
            and project.encoded(thermal.rows()) == (folder / "STEP_EQUIVALENCE.json").read_bytes()
            and release.audit(thermal, decks) == meta["deck_audit"]
            and release.budget(thermal, decks) == meta["resource_estimate"]
            and reference.sizes(thermal) == meta["reference_files"]
            and np.array_equal(np.flatnonzero(thermal.reactive_cells), meta["reference_alpha_element_offsets"]),
            "辐射热阶段的 APDL 命令、资源或独立字段不符合发布身份")
    require((root / "batch_entry.py").read_text("ascii") == ENTRY
            and project.load_json(root / "SINGLE_RUN_REQUEST.json")["standalone_approval_json"] == native_release.approval(root, meta),
            "辐射热阶段入口或启动批准对象不一致")
    return meta


def entry(root, options=None):
    return release.entry(root, options, verify_candidate=verify)
