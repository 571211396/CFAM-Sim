"""Prepare the minimal, non-authorizing production thermochemical native window."""

from pathlib import Path
import shutil
import sys

from ansys_simulation_agent.apdl_bpr_r3 import runner as r3
from ansys_simulation_agent.apdl_platform.paths import PROJECT, project_path
from ansys_simulation_agent.apdl_platform_phase2 import decks, package
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase3.material import load_card
from ansys_simulation_agent.apdl_platform_phase3.replay import Projection
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.evidence import read_json, write_json
from ansys_simulation_agent.apdl_platform_smp.surface import SurfaceCase, save_lines

from .engine import Coupler, Policy
from .solids import native_hgen_export, surface_mesh


POLICY = "SMP_PHASE4_THERMOCHEMICAL_ONE_TRIAL_POST_COMMIT_V1"
STATUS = "OFFLINE_PREPARED_PHASE4_THERMOCHEMICAL_NATIVE_VALIDATION_PENDING"
ENTRY = """from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT.parents[2] / 'src'))
from ansys_simulation_agent.apdl_platform_phase4.runner import entry

if __name__ == '__main__':
    raise SystemExit(entry(ROOT))
"""
GIB = 1024**3


def verified(root):
    v = read_json(root/"OFFLINE_RELEASE.json")
    require(root == project_path(root) and root.parent == smp.CANDIDATES and v["status"] == STATUS
            and v["engineering_policy"] == POLICY and v["backend"] == {"name": "ANSYS_BATCH_SMP", "threads": 4}
            and v["resources"]["sample_freshness_seconds"] == 8
            and v["MAPDL_launches"] == v["SOLVE_calls"] == 0 and v["resume"] is None
            and v["window"]["first"] == 1 and v["window"]["last"] == v["expected_solves"]
            and 3 <= v["expected_solves"] <= 24 and v["expected_solves"] in v["checkpoint_steps"]
            and v["python_runtime"] == {"executable": str(Path(sys.executable).resolve()),
                                        "base_executable": str(Path(sys._base_executable).resolve())},
            "Invalid Phase 4 native candidate")
    for path, pin in v["files"].items():
        verified_sha(path, pin)
    paths = set((root/"thermal").glob("*.inp"))
    require(paths == {Path(p) for p in v["files"] if Path(p).parent == root/"thermal" and p.endswith(".inp")}
            and sum(path.read_bytes().splitlines().count(b"SOLVE") for path in paths) == v["expected_solves"],
            "Signed APDL graph differs")
    return v


def load_model(root, release):
    case = SurfaceCase(root/"case.toml", material_snapshot=root/"materials/track.toml")
    policy, controls, mapping = Policy.load(root/"coupling.toml")
    card = load_card(root/"cure.toml", purpose="benchmark")
    require(policy.scheme in {"explicit", "oneway"} and case.steps == release["window"]["global_steps"],
            "Native production release is restricted to fixed-count synthetic validation")
    # The synthetic enthalpy/fraction is separate, but the load uses this
    # model's known actual density and volume.
    for entry in card.regions.values():
        if entry.heat:
            require(entry.density_kg_m3 == float(case.card.rho.values_SI[0]), "Reaction/thermal bulk density mismatch")
    return case, Coupler(Projection(surface_mesh(case), mapping), card, policy, controls)


def build(target, card_path, policy_path, *, last=12):
    require(type(last) is int and 3 <= last <= 24, "Use the bounded production short window")
    source, old, case, rows = package.source_package(r3.R3)
    target = project_path(target)
    require(target.parent == smp.CANDIDATES and not target.exists() and target.name.isascii()
            and target.name.replace("_", "").isalnum(), "Use a new simple candidate name in the signed workspace registry")
    require(shutil.disk_usage(PROJECT).free >= 3*GIB, "Insufficient local offline build space")
    folder = target/"thermal"
    folder.mkdir(parents=True, exist_ok=False)

    def preserve(relative):
        original = source/relative
        verified_sha(original, old["files"][str(original)])
        dest = target/relative
        if not dest.exists():
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(original, dest)
            verified_sha(dest, old["files"][str(original)])

    for path in ("case.toml", "materials/track.toml", "atomic_ack.py", "config/ack_case.toml",
                 "thermal/STEP_EQUIVALENCE.json", "thermal/model.inp"):
        preserve(path)
    shutil.copyfile(project_path(card_path), target/"cure.toml")
    shutil.copyfile(project_path(policy_path), target/"coupling.toml")
    pins = dict(old["files"])
    model_pin = package.model_pin(source, old)
    mesh = surface_mesh(case)
    prefix = (folder/"model.inp").read_text(encoding="ascii").splitlines()[:9]
    require("ET,1,278" in prefix and "KEYOPT,1,3,0" in prefix,
            "HGEN adapter requires the nonlayered SOLID278 production input")
    for i, row in enumerate(rows[:last], 1):
        tag, film = row["tag"], row["film"]
        require(tag == f"{i:03d}" and Path(film).name == film, "Unexpected signed step identity")
        preserve("thermal/"+film)
        original = {}
        for phase in ("setup", "pre", "solve", "post"):
            p = source/"thermal"/f"{phase}{tag}.inp"
            verified_sha(p, old["files"][str(p)])
            original[phase] = p.read_text(encoding="ascii").splitlines()
        out = {"setup": decks.setup_deck(original["setup"], True),
               "pre": decks.pre_deck(original["pre"], tag),
               "solve": decks.solve_deck(original["solve"], case.dt, True, i <= 3 or i == last),
               "post": decks.post_deck(original["post"], tag, True, i <= 3 or i == last)}
        decks.inject(out["pre"], f"*CFOPEN,pre{tag},flag", *native_hgen_export(tag, mesh))
        for phase, commands in out.items():
            save_lines(folder/f"{phase}{tag}.inp", commands)
    save_lines(folder/"run.inp", decks.master_deck([row["tag"] for row in rows[:last]], last, True))
    (target/"batch_entry.py").write_text(ENTRY, encoding="utf-8", newline="\n")
    code = [*Path(__file__).parent.glob("*.py"), *(Path(__file__).parent.parent/"apdl_platform_phase3").glob("*.py"),
            *(Path(__file__).parent.parent/"apdl_platform_phase2").glob("*.py"),
            *(Path(__file__).parent.parent/"cure").glob("*.py")]
    for path in [*target.rglob("*"), *code, source/"OFFLINE_RELEASE.json",
                 Path(sys.executable).resolve(), Path(sys._base_executable).resolve()]:
        if path.is_file():
            pin = sha_file(path)
            require(pins.get(str(path), pin) == pin, f"Release dependency conflict: {path}")
            pins[str(path)] = pin
    caps = {**old["resources"], "sample_freshness_seconds": 8, "wall_seconds": 1200, "working_bytes": 24*GIB,
            "owned_rss_bytes": 24*GIB, "startup_ram_bytes": 32*GIB, "startup_disk_bytes": 480*GIB}
    require(caps["job_commit_bytes"] >= caps["owned_rss_bytes"], "Requested RSS exceeds the Job commitment cap")
    label = target.name.upper()
    meta = {"status":STATUS, "engineering_policy":POLICY, "scope":f"{label}_SINGLE_RUN", "version":f"{label}_R1",
            "backend":{"name":"ANSYS_BATCH_SMP","threads":4}, "MAPDL_launches":0, "SOLVE_calls":0,
            "expected_solves":last, "window":{"first":1,"last":last,"global_steps":case.steps}, "model":model_pin,
            "case_id":case.id, "master":"run.inp", "compact":True, "checkpoint_steps":[1,2,3,last],
            "resume":None, "resources":caps, "storage_class":case.storage_class,
            "native_preflight_reference":old["native_preflight_reference"], "evidence_root":None,
            "code":{p.relative_to(PROJECT).as_posix(): pins[str(p)] for p in code},
            "files":pins, "python_runtime":{"executable":str(Path(sys.executable).resolve()),
                                         "base_executable":str(Path(sys._base_executable).resolve())}}
    load_model(target, meta)
    write_json(target/"OFFLINE_RELEASE.json", meta)
    verified(target)
    return package.native_request(target, meta)
