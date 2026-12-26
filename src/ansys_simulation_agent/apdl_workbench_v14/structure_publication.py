"""Build new structural releases without changing frozen validation packages."""

from pathlib import Path
import shutil
import sys

from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase5_followup import coordinate_release
from ansys_simulation_agent.apdl_platform_phase6 import native_structure
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_workbench import project

from . import release, structure, structure_dyadic, structure_live, structure_mesh


def prepare_engine(template):
    engine = structure_dyadic.bind_engine(template).decode("utf-8")
    # structure_live.seal binds the audit function after these edits. Keep the
    # per-stage payload in a separate name so the post-run call stays callable.
    return coordinate_release.edit(engine, (
        ('audit={**row,"errors":scientific', 'stage_report={**row,"errors":scientific'),
        ("write_json(file,audit)", "write_json(file,stage_report)"),
    ), structure_live.ENGINE).decode("utf-8")


def publish(source, *, steps=None, z_children=None):
    require(source.metadata["structure_input_ready"],"结构发布需要完整、可信已提交且安全关闭的原生热史")
    template = structure.previous.TEMPLATE
    manifest = template/"OFFLINE_RELEASE.json"
    base_pin = verified_sha(manifest,structure.previous.TEMPLATE_SHA)
    base = project.load_json(manifest)
    pins = {path:pin for path,pin in base["files"].items()
            if Path(path).suffix.lower() in {".py",".exe",".dll",".pyd"} and not Path(path).is_relative_to(template)}
    for name in (*structure_live.READER_FILES,structure_live.ENGINE):
        path = template/name
        pins[str(path)] = verified_sha(path,base["files"][str(path)])
    pins.update(source.structure_pins())
    pins.update({str(manifest):base_pin,str(source.candidate/"OFFLINE_RELEASE.json"):source.release_sha})
    for module in (sys.modules[__name__],structure_dyadic,structure_mesh):
        path = str(Path(module.__file__).resolve())
        pins[path] = sha_file(path)
    stamp = project.identity({"source":source.identity,"steps":steps,"z":z_children,
                             "publication_sha256":sha_file(__file__),"compiler_sha256":sha_file(structure_mesh.__file__),
                             "coordinate_input_sha256":sha_file(structure_dyadic.__file__)})[:12].lower()
    root = smp.CANDIDATES/(structure_live.PREFIX+stamp)
    if not root.exists():
        with release.staging("structure_publication") as stage:
            folder = stage/"structural"
            subdivisions = None if z_children is None else (2,2,z_children)
            graph = structure_mesh.compile_events(source,folder,steps,subdivisions)
            count = graph["selected_native_events"]
            for name in (structure.GRAPH,structure.PLAN,"REFERENCE.npz"):
                (folder/name).rename(stage/name)
            for name,commands in structure_dyadic.compiled(stage).items():
                (folder/name).write_bytes(("\n".join(commands)+"\n").encode("ascii"))
            for name in structure_live.READER_FILES:
                shutil.copyfile(template/name,stage/name)
            (stage/"config").mkdir()
            (stage/"config/ack_case.toml").write_text(f"[numerical]\nmax_steps = {count}\n",encoding="ascii")
            package_bytes = sum(path.stat().st_size for path in stage.rglob("*") if path.is_file())
            estimated = package_bytes+count*(8_388_608+graph["elements"]*12000+graph["nodes"]*(2000+106))
            require(estimated<=native_structure.CAPS["working_bytes"],"结构事件和节点回读估计超出签名预算")
            meta = {"case":"workbench_v14_elastic_substrate","source_native_index_sha256":source.identity,
                    "source_native_evidence":str(source.evidence),"expected_solves":count,"engineering_policy":smp.POLICY,
                    "coordinate_policy":coordinate_release.POLICY,"coordinate_input_policy":structure_dyadic.POLICY,
                    "source_acceptance_policy":structure.POLICY,"resources":native_structure.CAPS,
                    "closeout_policy":structure.native_suite.policy(),"backend":base["backend"],
                    "science_thresholds":structure.TOLERANCE,"master":structure.MASTER,
                    "python":str(Path(sys.executable).resolve()),"conditional_working_estimate_bytes":estimated}
            engine = prepare_engine((template/structure_live.ENGINE).read_text("utf-8"))
            structure_live.seal(stage,root,meta,pins,engine)
    structure_live.verify(root)
    return root
