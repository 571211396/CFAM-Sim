"""Publish new elastic structure jobs with the qualified isolated resource sampler."""

import argparse
import importlib.util
from pathlib import Path
import shutil
import sys

import psutil

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase5_followup import coordinate_release
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_workbench import project
from ansys_simulation_agent.apdl_workbench_v13 import runtime_inputs

from . import (native_data, release, resource_sampler, structure, structure_bulk_reader, structure_capacity,
               structure_dyadic, structure_guarded, structure_live, structure_mesh, structure_publication,
               structure_resource_monitor)


PREFIX = structure.PREFIX + "production_"
ENTRY = structure.ENTRY.replace("apdl_workbench_v14.structure import entry",
                                "apdl_workbench_v14.structure_production import entry")
ENGINE, WORKER = structure_guarded.ENGINE, structure_guarded.WORKER
MONITOR = {"policy": resource_sampler.POLICY, "resource_freshness_s": resource_sampler.FRESH_NS // 10**9,
           "per_job_query_seconds": resource_sampler.JOB_QUERY_NS // 10**9,
           "directory_chunk_entries": resource_sampler.CHUNK,
           "directory_entry_limit_per_root": resource_sampler.MAX_ENTRIES,
           "sampler_commit_bytes": structure_resource_monitor.SAMPLER_COMMIT_BYTES, "dpf_read_limit_s": 20}


def template_files():
    from ansys_simulation_agent import distribution
    template = distribution.ROOT/"engine/structural"
    base = distribution.templates(template)
    paths = dict(base["files"])
    for name in (*structure_live.READER_FILES, ENGINE):
        path = template / name
        paths[str(path)] = verified_sha(path, base["files"][str(path)])
    return template, base["backend"], paths | distribution.program_pins()


def runtime_pins():
    modules = (sys.modules[__name__], native_data, release, runtime_inputs, structure, structure_bulk_reader,
               structure_capacity, structure_dyadic, structure_guarded, structure_live, structure_mesh,
               structure_publication, structure_resource_monitor, resource_sampler,
               psutil, psutil._psplatform, psutil._psplatform.cext)
    paths = [Path(module.__file__).resolve() for module in modules]
    paths.extend((storage.DEFAULT_STORAGE_CONFIG.resolve(), Path(sys._base_executable).resolve()))
    return runtime_inputs.license_inputs() | {str(path): sha_file(path) for path in paths}


def engine_bytes(template):
    dyadic = structure_publication.prepare_engine((template / ENGINE).read_text("utf-8"))
    return structure_guarded.engine_bytes(structure_live.bind_engine(dyadic))


def worker_bytes(template):
    return structure_guarded.worker_bytes(structure_capacity.single_pass_worker((template / WORKER).read_bytes()))


def request(root, meta):
    return structure_live.request(root, meta) | {"monitor_policy": meta["monitor_policy"]}


def publish(source, *, steps=None, z_children=None):
    require(source.metadata["structure_input_ready"], "结构发布需要完整、可信已提交且安全关闭的原生热史")
    template, backend, template_pins = template_files()
    runtime = runtime_pins()
    pins = template_pins | runtime | source.structure_pins()
    pins[str(source.candidate / "OFFLINE_RELEASE.json")] = source.release_sha
    stamp = project.identity({"source": source.identity, "steps": steps, "z": z_children, "runtime": runtime,
                              "monitor": MONITOR, "resources": structure_capacity.CAPS})[:12].lower()
    root = smp.CANDIDATES / (PREFIX + stamp)
    if not root.exists():
        with release.staging("structure_production") as stage:
            folder = stage / "structural"
            subdivisions = None if z_children is None else (2, 2, z_children)
            graph = structure_mesh.compile_events(source, folder, steps, subdivisions)
            count = graph["selected_native_events"]
            for name in (structure.GRAPH, structure.PLAN, "REFERENCE.npz"):
                (folder / name).rename(stage / name)
            for name, commands in structure_dyadic.compiled(stage).items():
                (folder / name).write_bytes(("\n".join(commands) + "\n").encode("ascii"))
            (stage / "batch_entry.py").write_bytes(ENTRY.encode("ascii"))
            (stage / ENGINE).write_bytes(engine_bytes(template))
            (stage / WORKER).write_bytes(worker_bytes(template))
            shutil.copyfile(template / "atomic_ack.py", stage / "atomic_ack.py")
            (stage / "config").mkdir()
            (stage / "config/ack_case.toml").write_text(f"[numerical]\nmax_steps = {count}\n", encoding="ascii")
            package_bytes = sum(path.stat().st_size for path in stage.rglob("*") if path.is_file())
            estimated = package_bytes + count * (8_388_608 + graph["elements"] * 12000 + graph["nodes"] * 2106)
            require(estimated <= structure_capacity.CAPS["working_bytes"], "结构事件和节点回读估计超出签名预算")
            meta = release.identity(root.name, structure.STATUS, structure.POLICY) | {
                "case": "workbench_v14_elastic_substrate", "source_native_index_sha256": source.identity,
                "source_native_evidence": str(source.evidence), "expected_solves": count, "engineering_policy": smp.POLICY,
                "coordinate_policy": coordinate_release.POLICY, "coordinate_input_policy": structure_dyadic.POLICY,
                "source_acceptance_policy": structure.POLICY, "resources": structure_capacity.CAPS,
                "closeout_policy": structure.native_suite.policy(), "backend": backend, "science_thresholds": structure.TOLERANCE,
                "master": structure.MASTER, "python": str(Path(sys.executable).resolve()),
                "conditional_working_estimate_bytes": estimated, "runtime_integrity_policy": structure_live.POLICY,
                "runtime_inputs": pins, "monitor_policy": MONITOR,
            }
            release.commit(stage, root, meta, pins, request=request)
    verify(root)
    return root


def verify(path):
    root = project_path(path)
    meta = release.verify_inventory(root)
    template, backend, template_pins = template_files()
    pinned = meta["runtime_inputs"]
    require(root.name.startswith(PREFIX) and meta["status"] == structure.STATUS
            and meta["process_policy"] == meta["source_acceptance_policy"] == structure.POLICY
            and meta["engineering_policy"] == smp.POLICY and meta["runtime_integrity_policy"] == structure_live.POLICY
            and meta["coordinate_policy"] == coordinate_release.POLICY and meta["coordinate_input_policy"] == structure_dyadic.POLICY
            and meta["backend"] == backend and meta["resources"] == structure_capacity.CAPS and meta["monitor_policy"] == MONITOR
            and meta["closeout_policy"] == structure.native_suite.policy() and meta["science_thresholds"] == structure.TOLERANCE
            and meta["master"] == structure.MASTER and meta["python"] == str(Path(sys.executable).resolve())
            and pinned == {name: pin for name, pin in meta["files"].items() if not Path(name).is_relative_to(root)}
            and all(pinned.get(name) == pin for name, pin in (template_pins | runtime_pins()).items()),
            "结构候选的资源监控、依赖或科学协议发生变化")
    mesh, rows, _ = structure.decode_inputs(root)
    graph = project.load_json(root / structure.GRAPH)
    n = meta["expected_solves"]
    require(1 <= n == len(rows) == graph["selected_native_events"] <= 137
            and graph["source_index_sha256"] == meta["source_native_index_sha256"]
            and all(row["native_stage"] == i and row["comparison"] == structure.previous.COMPARISON
                    and len(row["active"]) == len(mesh.element_ids) and any(row["active"])
                    and (not row["released"] or graph["usable_release_exact_s"]) for i, row in enumerate(rows, 1)),
            "已签结构事件、活动域或释放身份不一致")
    folder = root / "structural"
    structure.audit_commands((folder / structure.MASTER).read_text("ascii").splitlines(),
        [(folder / f"hmdl{i:03}.inp").read_text("ascii").splitlines() for i in range(1, n + 1)])
    require((root / "batch_entry.py").read_bytes() == ENTRY.encode("ascii")
            and (root / ENGINE).read_bytes() == engine_bytes(template) and (root / WORKER).read_bytes() == worker_bytes(template)
            and project.load_json(root / "SINGLE_RUN_REQUEST.json") == request(root, meta) | {"candidate": str(root)},
            "发布命令、资源监控配置或启动申请不符")
    return meta


def entry(path, options=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--native-structure", action="store_true")
    parser.add_argument("--approval-file")
    parser.add_argument("--approval-sha256")
    parser.add_argument("--evidence-root")
    args = parser.parse_args(options)
    root = project_path(path)
    meta = verify(root)
    if args.plan:
        print(project.encoded(project.load_json(root / "SINGLE_RUN_REQUEST.json")).decode("utf-8"), end="")
        return 0
    smp.configure(root)
    grant = smp.approved_grant(root, meta, args.approval_file, args.approval_sha256)
    require(grant.get("production_closeout_policy") == meta["closeout_policy"]["name"]
            and grant.get("source_acceptance_policy") == structure.POLICY
            and grant.get("coordinate_policy_approval") == coordinate_release.POLICY and args.evidence_root,
            "独立监控结构候选需要对应的正式单次批准")
    spec = importlib.util.spec_from_file_location("signed_wb14_production_structure", root / ENGINE)
    controller = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(controller)
    with smp.launch_lock():
        report = controller.run(root, meta, grant, smp.Evidence(project_path(args.evidence_root)))
    print(project.encoded(report).decode("utf-8"), end="")
    return 0 if report["status"] == "NATIVE_STRUCTURE_AND_CLOSEOUT_VERIFIED" else 2


class Dataset(structure.Dataset):
    def __init__(self, candidate, evidence, index):
        self.release = verify(candidate)
        (self.candidate, self.evidence, self.identity, self.release_sha,
         self.pins, self.receipt, self.work) = native_data.authenticated_run(candidate, evidence, index, structural=True)
        self.key = self.release["case_id"]
        self.mesh, self.rows, self.reference = structure.decode_inputs(self.candidate)
        self.count, self.pin = len(self.rows), self.identity
        expected = list(range(1, self.count + 1))
        require(self.receipt["actual_POST_ACK"] == self.receipt["stages_POST_committed"] == expected
                and self.receipt["SOLVE_calls"] == self.count, "结构结果缺少正式事件提交")
        self.metadata = {"frames": self.count, "science": self.receipt["science"],
                         "engineering": self.receipt["status"], "source_sha256": self.identity}
