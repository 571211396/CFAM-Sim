"""Publish a readback revision of an unchanged, previously ingested APDL mesh."""

from contextlib import closing
from fractions import Fraction
from pathlib import Path
import shutil
import time
from uuid import uuid4

import numpy as np

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase6 import native_release
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_workbench import project

from . import track_release


POLICY = "SIGNED_APDL_INGESTED_BINARY64_WITH_ARCHIVED_FULL_MESH_PREFLIGHT_V1"
SCHEMA = "APDL_WB13_ARCHIVED_MESH_INGEST_PROOF_V1"
MAX_FIXTURE_BYTES = 512 * 1024**2


def archived_mesh(planned, proof, relative_area_limit):
    """Use measured native axis values for readback only. Keep the solver deck unchanged."""
    coordinates = np.asarray(planned["nodes"], dtype=np.float64)
    conn = np.asarray(planned["connectivity_1_based"], dtype=np.intp) - 1
    require(len(coordinates) == proof["nodes"] and len(conn) == proof["solids"],
            "归档坐标证明的节点数或实体数与原模型不同")
    native = np.empty_like(coordinates)
    for axis, name in enumerate("xyz"):
        unique, inverse = np.unique(coordinates[:, axis], return_inverse=True)
        expected = np.array([float.fromhex(value) for value in proof["axes"][name]["planned_binary64"]])
        measured = np.array([float.fromhex(value) for value in proof["axes"][name]["native_binary64"]])
        require(np.array_equal(unique, expected) and measured.shape == unique.shape
                and np.isfinite(measured).all() and np.all(np.diff(measured) > 0)
                and np.array_equal(np.sign(unique), np.sign(measured)),
                f"归档 {name.upper()} 轴改变了已签名的网格坐标身份或顺序")
        native[:, axis] = measured[inverse]
    maximum = float(np.max(np.abs(native - coordinates)))
    require(maximum == proof["actual_coordinate_delta_max_m"], "归档原生坐标差不匹配")
    original_size = np.ptp(coordinates[conn], axis=1)
    ingested_size = np.ptp(native[conn], axis=1)
    require(np.all(original_size > 0) and np.all(ingested_size > 0), "实体参考坐标出现退化")
    lengths = np.max(np.abs(ingested_size / original_size - 1.))
    volumes = np.max(np.abs(ingested_size.prod(axis=1) / original_size.prod(axis=1) - 1.))
    surfaces = max(np.max(np.abs(ingested_size[:, [a, b]].prod(axis=1) /
                                 original_size[:, [a, b]].prod(axis=1) - 1.))
                   for a, b in ((0, 1), (0, 2), (1, 2)))
    require(max(lengths, volumes, surfaces) <= relative_area_limit,
            "实测原生坐标改变了已签名的几何尺度、体积或表面积")
    return (planned | {"nodes": native.tolist(), "coordinate_basis": POLICY},
            {"max_difference_m": maximum, "max_length_relative_difference": float(lengths),
             "max_volume_relative_difference": float(volumes), "max_area_relative_difference": float(surfaces)})


def closed_source(proof):
    source, evidence = (project_path(proof[key]) for key in ("source_candidate", "source_evidence"))
    work = Path(proof["source_work"]).resolve(strict=True)
    require(source.name.startswith(track_release.PRODUCTION_PREFIX) and evidence.parent == smp.RUNS
            and work.parent == storage.storage_paths().mapdl_run_root.resolve(strict=True),
            "归档坐标的候选、证据目录或原生工作区不在允许的 工作区卷范围")
    for path, key in ((source / "OFFLINE_RELEASE.json", "source_release_sha256"),
                      (source / "NATIVE_MESH.json", "source_native_mesh_sha256"),
                      (source / "thermal/model.inp", "source_model_deck_sha256"),
                      (evidence / "BATCH_NATIVE_RECEIPT.json", "source_native_receipt_sha256"),
                      (evidence / "NATIVE_EVIDENCE_SHA256_INDEX.json", "source_native_evidence_index_sha256")):
        verified_sha(path, proof[key])
    receipt = project.load_json(evidence / "BATCH_NATIVE_RECEIPT.json")
    index = project.load_json(evidence / "NATIVE_EVIDENCE_SHA256_INDEX.json")["files"]
    require(receipt["work"] == str(work) and receipt["MAPDL_launches"] == receipt["SOLVE_calls"] == 1
            and receipt["committed_steps"] == 0 and receipt["data_integrity"] and receipt["monitor_closed"]
            and not receipt.get("resource_fault")
            and receipt["claim"]["binding"]["release_sha256"] == proof["source_release_sha256"],
            "坐标夹具须来自证据完整、监控已关闭、首步未提交的原生运行")
    paths = {"rth": work / "check001.rth", "db": work / "check001.db", "temperature": work / "t001.txt"}
    fixture = {}
    for key, path in paths.items():
        field = "source_apdl_temperature_sha256" if key == "temperature" else f"source_{key}_sha256"
        pin = verified_sha(path, proof[field])
        if key in {"db", "rth"}:
            require(index[str(path)] == pin, "归档 DB/RTH 缺少原生文件索引绑定")
        fixture[key] = {"path": str(path), "sha256": pin}
    return source, evidence, fixture


def archive_preflight(reader, monitor, case, archive):
    """Run the signed resident worker on the full archived mesh before claiming MAPDL."""
    from windows_path_guard import RootLease
    from ansys_simulation_agent.apdl_bpr_r2.reader import protected_input
    from ansys_simulation_agent.apdl_platform_smp.surface_run import vector

    monitor.check()
    copies = {}
    for key in ("rth", "db"):
        entry = archive[key]
        original = Path(entry["path"]).resolve(strict=True)
        target = monitor.work / f"native_mesh_preflight.{key}"
        with closing(RootLease(original.parent)) as lease, protected_input(lease, original, MAX_FIXTURE_BYTES):
            with original.open("rb") as raw, target.open("xb") as output:
                shutil.copyfileobj(raw, output, 1024**2)
            copies[key] = target, monitor.publish(target, "SIGNED_FULL_MESH_PREFLIGHT_ARCHIVE", entry["sha256"])
    temp = archive["temperature"]
    path = Path(temp["path"]).resolve(strict=True)
    with closing(RootLease(path.parent)) as lease, protected_input(lease, path, 16 * 1024**2):
        verified_sha(path, temp["sha256"])
        expected = vector(path.read_bytes(), case.mesh.node_count)
    rth, rp = copies["rth"]
    db, dp = copies["db"]
    remaining = time.monotonic() + archive["read_seconds"]
    all_values, proof = reader.read(rth, rp, nodes=case.mesh.node_count, elements=archive["elements"],
                                   native_time=float(Fraction(archive["native_time_s"])), deadline=remaining,
                                   database=db, db_pin=dp)
    require(np.array_equal(all_values.view("<u8"), expected.view("<u8"))
            and proof.get("path_process_solid_topology_verified") is True
            and proof["coordinate_readback"]["adjacent_binary64_components"] == 0,
            "已归档的完整网格坐标、拓扑或温度未通过实际 DPF 启动前回放")
    return proof | {"temperatures_bitwise_equal": True, "role": "ARCHIVED_PREFLIGHT_ONLY"}


def publish(proof_file, diagnostic_file):
    proof_file, diagnostic_file = map(project_path, (proof_file, diagnostic_file))
    proof, diagnostic = map(project.load_json, (proof_file, diagnostic_file))
    require(proof["schema"] == SCHEMA and proof["native_coordinates_DPF_vs_binary_reader_bitwise_equal"]
            and proof["native_temperatures_DPF_vs_binary_reader_bitwise_equal"]
            and proof["native_CONNECTIVITY_matches_planned"] and diagnostic["binary64_dpf_apdl_T_exact"]
            and diagnostic["native_surface_rates_within_gate"] and diagnostic["native_surface_id_equal"]
            and diagnostic["native_liveness_equal"] and diagnostic["native_material_equal"]
            and diagnostic["native_material_axis_equal"] and diagnostic["all_hgen_zero"]
            and diagnostic["source_R1_release_sha256"] == proof["source_release_sha256"]
            and diagnostic["RTH_sha256"] == proof["source_rth_sha256"]
            and diagnostic["DB_sha256"] == proof["source_db_sha256"],
            "发布需要同一原生首步的双读取器、几何、温度及载荷证据")
    source, evidence, fixture = closed_source(proof)
    base = track_release.verify(source)
    limits = base["science_limits"]
    heat_budget = diagnostic["laser_J"] + abs(diagnostic["birth_J"])
    require(diagnostic["expected_dt_s"] > 0 and diagnostic["native_volume_max_relative_diff"] <= 1e-9
            and diagnostic["native_area_max_relative_diff"] <= limits["surface_area_relative"]
            and diagnostic["native_active_vs_reference_max_abs_K"] <= limits["local_active_temperature_abs_K"]
            and abs(diagnostic["thermal_energy_residual_J"]) <= limits["energy_abs_floor_J"]
                + limits["cumulative_enthalpy_relative"] * heat_budget,
            "未提交首步的离线温度、几何或焓残差超过原签名判据")
    model_path = source / "NATIVE_MESH.json"
    limit = limits["surface_area_relative"]
    mesh, geometry = archived_mesh(project.load_json(model_path), proof, limit)
    estimate = diagnostic["native_warning_projection"]["estimated_raw_bytes"]
    require(estimate < base["resources"]["log_review_bytes"], "已有警告的日志规模预测超出原签名日志预算")
    fixture_bytes = sum(Path(fixture[key]["path"]).stat().st_size for key in ("rth", "db"))
    require(base["resource_estimate"]["conditional_working_estimate_bytes"] + fixture_bytes
            <= base["resources"]["working_bytes"], "完整归档启动前夹具超出原工作数据预算")
    fixture.update(nodes=proof["nodes"], elements=diagnostic["element_count"],
                   native_time_s=project.load_json(source / "thermal/STEP_EQUIVALENCE.json")[0]["dt_s"],
                   read_seconds=base["resources"]["DPF_read_seconds"], archive_bytes=fixture_bytes)
    local_code = Path(__file__).resolve()
    fingerprint = project.identity([proof["source_release_sha256"], sha_file(proof_file),
                                    sha_file(diagnostic_file), sha_file(local_code)])[:12].lower()
    case_id = f"{track_release.PRODUCTION_PREFIX}ingest_r2_{fingerprint}"
    root = smp.CANDIDATES / case_id
    if root.exists():
        track_release.verify(root)
        return root
    stage = smp.CANDIDATES / f".wb13_ingest_{uuid4().hex}"
    stage.mkdir()
    try:
        revised = {"NATIVE_MESH.json", track_release.WORKER, native_release.ENGINE}
        for filename in base["files"]:
            path = Path(filename)
            if path.is_relative_to(source) and path.relative_to(source).as_posix() not in revised:
                target = stage / path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
        project.write_exclusive(stage / "NATIVE_MESH.json", mesh | {"archive_proof_sha256": sha_file(proof_file)})
        worker = native_release.substitute((source / track_release.WORKER).read_text("utf-8"),
            ((proof["source_native_mesh_sha256"], sha_file(stage / "NATIVE_MESH.json")),), "DPF geometry signature")
        engine = native_release.substitute((source / native_release.ENGINE).read_text("utf-8"), (
            ("from ansys_simulation_agent.apdl_platform_smp import runner as smp",
             "from ansys_simulation_agent.apdl_platform_smp import runner as smp\n"
             "from ansys_simulation_agent.apdl_workbench_v13.production_ingest import archive_preflight"),
            ('maximum_requests=len(release["checkpoint_steps"])+2', 'maximum_requests=len(release["checkpoint_steps"])+3'),
            ('                ready["official_license"] =',
             '                ready["archived_full_mesh"] = archive_preflight(worker, monitor, case, release["archive_preflight"])\n'
             '                ready["official_license"] ='),
        ), "full-mesh DPF replay before native claim")
        for name, code in ((track_release.WORKER, worker), (native_release.ENGINE, engine)):
            compile(code, name, "exec")
            (stage / name).write_text(code, encoding="utf-8", newline="\n")
        live = dict(base["runtime_inputs"])
        added = (local_code, proof_file, diagnostic_file, model_path, source / "OFFLINE_RELEASE.json",
                 evidence / "BATCH_NATIVE_RECEIPT.json", evidence / "NATIVE_EVIDENCE_SHA256_INDEX.json")
        live.update({str(path): sha_file(path) for path in added})
        live.update({row["path"]: row["sha256"] for key, row in fixture.items() if key in {"rth", "db", "temperature"}})
        files = live | {str(root / path.relative_to(stage)): sha_file(path)
                        for path in stage.rglob("*") if path.is_file()}
        release = base | {"case_id": case_id, "scope": case_id.upper() + "_SINGLE_RUN", "version": case_id.upper() + "_R1",
                          "runtime_inputs": live, "files": files, "archive_preflight": fixture,
                          "readback_revision": {"policy": POLICY, "source_release_sha256": proof["source_release_sha256"],
                              "source_model_deck_sha256": proof["source_model_deck_sha256"], "geometry": geometry,
                              "native_log_projection_bytes": estimate, "original_limits_unchanged": True},
                          "code": base["code"] | {local_code.relative_to(project.PROJECT).as_posix(): sha_file(local_code)}}
        project.write_exclusive(stage / "OFFLINE_RELEASE.json", release)
        request = native_release.request(stage, release) | {"candidate": str(root), "entry": str(root / "batch_entry.py"),
            "release": str(root / "OFFLINE_RELEASE.json"), "reference": str(root / "WORKBENCH_INDEPENDENT_REFERENCE.json"),
            "budget": base["resource_estimate"], "readback_revision": release["readback_revision"],
            "archive_preflight": {"nodes": fixture["nodes"], "bytes": fixture_bytes, "role": "ARCHIVED_PREFLIGHT_ONLY"}}
        project.write_exclusive(stage / "SINGLE_RUN_REQUEST.json", request)
        for path, digest in base["files"].items():
            original = Path(path)
            if original.is_relative_to(source) and original.relative_to(source).as_posix() not in revised:
                verified_sha(stage / original.relative_to(source), digest)
        stage.rename(root)
    finally:
        if stage.exists():
            require(stage.resolve().parent == smp.CANDIDATES.resolve() and stage.name.startswith(".wb13_ingest_"),
                    "坐标读回修订暂存目录位置不符")
            shutil.rmtree(stage)
    track_release.verify(root)
    return root
