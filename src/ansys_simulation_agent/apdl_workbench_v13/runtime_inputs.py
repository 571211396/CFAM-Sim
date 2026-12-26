"""Fingerprints of the current installation and local DPF proof."""
from pathlib import Path
from ansys_simulation_agent.apdl_platform_phase3.history import require, verified_sha
from ansys_simulation_agent.apdl_platform_phase6 import native_release
from ansys_simulation_agent.apdl_workbench import project
from ansys_simulation_agent.distribution import license_inputs, readback

def pins(base, baseline):
    files = dict(baseline["files"])
    files.update(license_inputs())
    for item in readback().values():
        if isinstance(item, dict):
            files[item["path"]] = item["sha256"]
    return files

def bind_engine(body):
    return native_release.substitute(body, (
        ("    import io_validation as baseline",
         "    import io_validation as baseline\n    from ansys_simulation_agent.apdl_workbench_v13 import runtime_inputs"),
        ('baseline.joint_audit(evidence, "JOINT_PRELAUNCH_INTEGRITY.json")',
         'runtime_inputs.audit(root, release, evidence, "JOINT_PRELAUNCH_INTEGRITY.json")'),
        ('baseline.joint_audit(evidence, "JOINT_POSTRUN_INTEGRITY.json")',
         'runtime_inputs.audit(root, release, evidence, "JOINT_POSTRUN_INTEGRITY.json")'),
    ),"protected live inputs and licence checks")


def audit(root, release, evidence, name):
    """Recheck live dependencies before and after the guarded solve."""
    expected = release["runtime_inputs"]
    require(expected and all(release["files"].get(path) == digest
              and not Path(path).is_relative_to(root) for path, digest in expected.items()),
            "签名运行依赖与文件清单不一致")
    checked = {path: verified_sha(Path(path), digest) for path, digest in expected.items()}
    require(all(checked.get(path) == digest for path, digest in license_inputs().items()),
            "许可证输入未完整签入候选")
    require(project.load_json(root/"OFFLINE_RELEASE.json") == release, "签名发布内容发生变化")
    evidence.write_json(name, {"status": "PASS", "files": checked,
        "scope": "Signed live runtime, configuration, licensing, and compact independent native readback inputs",
        "retired_test_payloads_required": False})
