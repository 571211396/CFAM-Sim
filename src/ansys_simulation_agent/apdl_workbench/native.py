"""New project releases through the guarded Phase 6 SMP/DPF execution kernel."""

from copy import copy, deepcopy
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

from ansys_simulation_agent.apdl_platform.paths import PROJECT, project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase3.material import Binding, Card
from ansys_simulation_agent.apdl_platform_phase3.replay import Projection
from ansys_simulation_agent.apdl_platform_phase4.engine import Coupler, Policy
from ansys_simulation_agent.apdl_platform_phase6 import native_model, native_release
from ansys_simulation_agent.apdl_platform_production import production_closeout
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.surface import save_lines
from ansys_simulation_agent.orientation import build_mapdl_orientation_field

from . import project


KERNEL = "apdl_phase6_multitrack_hgen_91_20261203_r2"
POLICY = "WORKBENCH_V1_NATIVE_VARIABLE_CLOCK_GAUSS8_POST_COMMIT"
WINDOW = "signed_workbench_window.py"
MODEL = "WORKBENCH_PROJECT.json"
REVIEW = "WORKBENCH_INDEPENDENT_REFERENCE.json"
STATUS = "OFFLINE_PREPARED_WORKBENCH_V1_NATIVE_PENDING"
ENTRY = native_release.ENTRY.replace("apdl_platform_phase6.native_release", "apdl_workbench.native")
NATIVE_MODES = {"TRANSIENT_THERMAL", "DEPOSITION_THERMAL", "THERMAL_CURE", "COUPLED"}


def resources(options):
    require(set(options) <= set(project.DEFAULT_RESOURCES), "Unknown resource settings")
    requested = project.DEFAULT_RESOURCES | options
    wall = requested["wall_seconds"]
    threads = requested["threads"]
    require(type(wall) is int and 60 <= wall <= 900 and type(threads) is int and 1 <= threads <= 4,
            "The workbench channel supports 60–900 s and 1–4 SMP threads")
    for field, maximum in (("working_GiB", 2), ("rss_GiB", 3)):
        require(type(requested[field]) in (float,int) and .5 <= requested[field] <= maximum, f"Invalid {field} limit")
    caps = native_release.CAPS | {"wall_seconds":wall, "working_bytes":int(requested["working_GiB"]*project.GIB),
                                 "owned_rss_bytes":int(requested["rss_GiB"]*project.GIB)}
    return caps, {"name":"ANSYS_BATCH_SMP", "threads":threads}


class WorkbenchModel(native_model.ProcessModel):
    def __init__(self, doc, directory):
        self.doc, self.directory = doc, directory
        self.process, self.settings, self.cards, self.thermal = project.process_of(doc, directory)
        self.resources, self.backend = resources(doc.get("resources", {}))
        self.definition = self.process.mesh
        self.steps = len(self.process.intervals)
        marks = doc["solver"].get("checkpoint_steps")
        if marks is None:
            marks = sorted({1, min(2, self.steps), min(3, self.steps), self.steps})
        require(isinstance(marks, list) and all(type(i) is int and 1 <= i <= self.steps for i in marks)
                and marks == sorted(set(marks)) and marks[0:1] == [1] and marks[-1:] == [self.steps],
                "Checkpoint steps must be unique, sorted, and include the first and final increments")
        self.checkpoints = tuple(marks)
        self.conn = self.definition.connectivity+1
        self.initial = float(self.settings["ambient_K"])
        self.start_temperature = float(self.settings["initial_K"])
        self.mesh = SimpleNamespace(node_count=len(self.definition.node_ids))
        require(np.array_equal(np.unique(self.conn), self.definition.node_ids), "Native solid nodes must be attached to the topology")
        self.orientation = build_mapdl_orientation_field(self.definition.axes)
        self.face_material = max(self.cards)+1
        self.physics = native_model.DiscreteHeat(self.definition, self.thermal, self.initial, self.settings["film_W_m2K"])
        self.thermal_ranges={}
        for mid,card in self.cards.items():
            bounds=card["thermal"].get("valid_T_K")
            require(bounds is not None or card["classification"]=="SYNTHETIC_BENCHMARK",
                    f"{card['name']}: real thermal properties require a documented Kelvin range")
            if bounds is not None:
                require(len(bounds)==2 and np.isfinite(bounds).all() and 0 < bounds[0] < bounds[1],
                        f"{card['name']}: invalid thermal evidence limits")
                self.thermal_ranges[mid]=tuple(bounds)

    @property
    def feedback(self):
        return self.doc["mode"] in {"COUPLED", "THERMAL_CURE_RESIDUAL"}

    def require_temperature_domain(self,temperature,active):
        for mid,(low,high) in self.thermal_ranges.items():
            nodes=np.unique(self.definition.connectivity[active & (self.definition.material_ids==mid)])
            sample=temperature[nodes]
            require(np.all((sample>=low) & (sample<=high)),
                    f"Material {mid}: current active temperature is outside {low:g}–{high:g} K")

    def coupler(self, pin, *, scheme=None):
        mapping = {}
        thermal_only = self.doc["mode"] not in project.CURE_MODES
        laws = {mid:project.material_cure(card,self.directory,feedback=self.feedback,purpose=self.doc["case_class"])
                for mid,card in self.cards.items()} if not thermal_only else {}
        for region, cell in zip(self.definition.regions, self.process.cells, strict=True):
            mid = cell.track.material
            law, heat = laws.get(mid, (None, None))
            if law is None:
                binding = Binding(None, None, "Thermal-only simulation or explicitly inert card")
            else:
                key = "existing_alpha" if cell.existing else "deposited_alpha"
                binding = Binding(law, self.cards[mid]["cure"][key], self.cards[mid]["source"], self.thermal[mid].density, heat)
            mapping[mid, str(region)] = binding
        classification = next(iter(self.cards.values()))["classification"]
        need_zero = classification == "SYNTHETIC_BENCHMARK" and all(c["classification"] == classification for c in self.cards.values())
        card = Card(self.doc["title"], classification, self.doc["project_id"], "SEE_MATERIAL_CARDS",
                    "Verifiable per-material data in the SI project snapshot", pin, mapping)
        rule = scheme or ("explicit" if self.feedback else "oneway")
        return Coupler(Projection(self.definition,"gauss8"),card,
                       Policy(rule,permit_missing_heat_for_zero_benchmark=need_zero))


def summary(model):
    mesh = model.definition
    mode = model.doc["mode"]
    return {"project_id":model.doc["project_id"], "mode":mode, "units":"SI",
            "native_channel":mode in NATIVE_MODES, "nodes":model.mesh.node_count,
            "solid_elements":len(model.conn), "volume_m3":float(mesh.volume_m3.sum()),
            "initially_active":int(np.count_nonzero(mesh.first_active_step == 0)),
            "birth_events":sum(bool(frame.born.any()) for frame in model.process.intervals),
            "new_solids":int(np.count_nonzero(mesh.first_active_step)), "overlapping_candidates":len(model.process.overlaps),
            "physical_steps":model.steps, "final_time_s":str(model.process.intervals[-1].right_s),
            "planned_laser_J":sum(r["laser_energy_J"] for r in model.rows()), "mesh_sha256":mesh.fingerprint(),
            "checkpoint_steps":model.checkpoints, "resources":model.resources, "backend":model.backend}


def compile_project(path):
    p = Path(path).resolve(strict=True)
    return WorkbenchModel(project.read_project(p), p.parent)


def independent_reference(model, pin, code):
    # The inherited reference uses .initial only to seed the initial state.
    seed_model = copy(model)
    seed_model.initial = model.start_temperature
    coupled = model.coupler(pin)
    coupled_fields = native_model.physics_reference(seed_model,coupled,model.contract(coupled,pin,code))
    if model.feedback:
        zero = model.coupler(pin,scheme="oneway")
        zero_fields = native_model.physics_reference(seed_model,zero,model.contract(zero,pin,code))
    else:
        zero_fields = coupled_fields
    signal = max(float(np.abs(coupled_fields["temperature_K"][i,live]-zero_fields["temperature_K"][i,live]).max())
                 for i, row in enumerate(model.process.intervals)
                 for live in [np.unique(model.definition.connectivity[row.active])])
    thresholds = native_model.LIMITS
    has_heat = bool(coupled_fields["hgen_W_m3"].any())
    if has_heat:
        require(signal > 2*thresholds["global_active_temperature_abs_K"],
                "This candidate's synthetic feedback signal cannot be distinguished at the signed temperature tolerance")
    require(np.isfinite(coupled_fields["temperature_K"]).all(), "Independent temperature reference is not finite")
    for row,temp in zip(model.process.intervals,coupled_fields["temperature_K"],strict=True):
        model.require_temperature_domain(temp,row.active)
    return coupled_fields, zero_fields, {"source":"INDEPENDENT_NATIVE_DISCRETIZATION", "maximum_active_HGEN_signal_K":signal,
        "resolved_feedback_signal_required":has_heat, "scheme":coupled.policy.scheme, "science_limits":thresholds,
        "cumulative_energy_J":coupled_fields["ledger"], "zero_feedback_energy_J":zero_fields["ledger"],
        "discretization":"SOLID278 matching HEX8, lumped sensible capacity, SURF152 face quadrature, backward Euler",
        "temperature_criterion":"0.005 K one-step and 0.010 K full-history on common active nodes",
        "cure_criterion":"0.0001 absolute Gauss8 alpha on active reactive cells",
        "energy_criterion":"Existing Phase 6 3% cumulative physical sensible enthalpy with inherited absolute floor"}


def reference_code():
    files = (Path(__file__).resolve(),Path(project.__file__).resolve(),Path(native_model.__file__).resolve())
    return {p.relative_to(PROJECT).as_posix():sha_file(p) for p in files}


def snapshot(model):
    doc = deepcopy(model.doc)
    doc["materials"] = deepcopy(list(model.cards.values()))
    for card in doc["materials"]:
        law = card.get("cure", {}).get("law", {})
        for item in law.get("fit", {}).values():
            if isinstance(item, dict) and "path" in item:
                item["path"] = str((model.directory/item["path"]).resolve(strict=True))
    doc["baseline_evidence"] = [{**item,"path":str((model.directory/item["path"]).resolve(strict=True))}
                                    for item in doc.get("baseline_evidence", [])]
    doc.pop("results", None)
    return doc


def kernel():
    from ansys_simulation_agent import distribution
    root = PROJECT/"engine/thermal"
    release = distribution.templates(root)
    for name in (native_release.ENGINE, native_release.WORKER, "atomic_ack.py"):
        verified_sha(root/name, release["files"][str(root/name)])
    return root, release


def generated_windows(old_pin):
    """Keep PRE/POST, binary64, DPF and all original scientific gates unchanged."""
    source = Path(native_model.__file__).with_name("native_window.py")
    verified_sha(source,old_pin)
    return native_release.substitute(source.read_text("utf-8"), (
        ("from .native_model import LIMITS", "from ansys_simulation_agent.apdl_platform_phase6.native_model import LIMITS"),
        ("np.full(model.mesh.node_count, model.initial)", "np.full(model.mesh.node_count, model.start_temperature)"),
        ("intended = chemical.hgen_W_m3", "intended = (chemical.hgen_W_m3 if self.coupler.policy.scheme == 'explicit'\n"
         "                    else np.zeros_like(chemical.hgen_W_m3))"),
        ("        accepted = self.coupler.finish", "        if self.coupler.policy.scheme == 'oneway':\n"
         "            chemical = self.coupler.chemistry(prepared, temp)\n        accepted = self.coupler.finish"),
        ("        self.exported_steps.add(self.step)", "        self.exported_steps.add(self.step)\n"
         "        self.case.require_temperature_domain(temp, frame.active)\n"
         "        self.case.require_temperature_domain(self.seed, frame.active)"),
        ('"trial":1,"mode":"explicit"', '"trial":1,"mode":self.coupler.policy.scheme'),
        ('        require(maximum > 2*LIMITS["global_active_temperature_abs_K"],',
         '        require(not self.release["require_feedback_signal"] or maximum > 2*LIMITS["global_active_temperature_abs_K"],'),
    ), "Phase 6 process transaction")


def generated_scripts(base, baseline, mesh_pin):
    e = (base/native_release.ENGINE).read_text("utf-8")
    engine = native_release.substitute(e, (
        ("from ansys_simulation_agent.apdl_platform_phase6.native_release import load_model, read_reference, WORKER",
         "from ansys_simulation_agent.apdl_workbench.native import load_model, read_reference, WORKER"),
        ("from ansys_simulation_agent.apdl_platform_phase6.native_window import ProcessWindow",
         "from signed_workbench_window import ProcessWindow"),
    ), "Phase 6 engine bootstrap")
    w = (base/native_release.WORKER).read_text("utf-8")
    old_mesh = "__BOUND_MESH_SHA256__"
    worker = native_release.substitute(w, ((f'"{old_mesh}"', f'"{mesh_pin}"'),), "resident DPF mesh signature")
    freeze = baseline["files"][str(Path(native_model.__file__).with_name("native_window.py"))]
    components = {"batch_entry.py":ENTRY, native_release.ENGINE:engine, native_release.WORKER:worker,
                  WINDOW:generated_windows(freeze)}
    for name, source in components.items():
        compile(source,name,"exec")
    return components


WORKER = native_release.WORKER


def load_model(root, release):
    model = WorkbenchModel(project.read_project(root/MODEL),root)
    process = root/"PROCESS_INPUT.json"
    pin = verified_sha(process,release["model"]["payload_sha256"])
    require(project.encoded(project.load_json(process)) == project.encoded(model.inputs()),
            "Recompiled inputs differ from the sealed process")
    require(model.steps == release["expected_solves"] and model.definition.fingerprint() == release["model"]["mesh_sha256"]
            and model.resources == release["resources"] and model.backend == release["backend"], "Release model or resources changed")
    return model, model.coupler(pin)


def read_reference(root):
    with np.load(root/"THERMAL_REFERENCE.npz",allow_pickle=False) as arrays:
        return {key:arrays[key] for key in arrays.files}


def validate(path):
    model = compile_project(path)
    return summary(model)


def plan(path):
    model = compile_project(path)
    if model.doc["mode"] in NATIVE_MODES:
        _, _, review = independent_reference(model,project.identity(snapshot(model)),reference_code())
        return summary(model) | {"independent_comparison":review,"native_launches":0}
    reasons = {"STEADY_THERMAL":"Existing steady reference archives open for analysis. Generic steady publication is outside this release",
               "THERMAL_STRESS":"Build a transient thermal stage and a separate signed structural candidate from accepted thermal states",
               "THERMAL_CURE_RESIDUAL":"Build a coupled thermal stage and transfer only jointly committed states to the structural stage"}
    return summary(model) | {"native_launches":0,"workflow_boundary":reasons[model.doc["mode"]]}


def build(path, output):
    model = compile_project(path)
    target = project.output_directory(output)
    target.mkdir(parents=True,exist_ok=False)
    project.write_exclusive(target/MODEL,snapshot(model))
    project.write_exclusive(target/"PROCESS_INPUT.json",model.inputs())
    project.write_exclusive(target/"PLAN.json",summary(model))
    if model.doc["mode"] in NATIVE_MODES:
        target.joinpath("thermal").mkdir()
        for name,lines in native_release.thermal_decks(model).items():
            save_lines(target/"thermal"/name,lines)
        _, _, review = independent_reference(model,project.identity(snapshot(model)),reference_code())
        project.write_exclusive(target/REVIEW,review)
    return target


def publish(path, *, build_dir=None):
    from ansys_simulation_agent.apdl_workbench_v13 import runtime_inputs

    model = compile_project(path)
    require(model.doc["mode"] in NATIVE_MODES, "Select a supported native thermal stage before publishing")
    document = snapshot(model)
    if build_dir is not None:
        stage = project.output_directory(build_dir)
        require(project.identity(project.read_project(stage/MODEL)) == project.identity(document),
                "The saved project differs from the built revision")
    base, baseline = kernel()
    local = Path(__file__).resolve().parent
    identity_source = {**{p.name:sha_file(p) for p in (local/"native.py",local/"project.py")}, "kernel":sha_file(PROJECT/"config/program.json")}
    policy = Path(runtime_inputs.__file__)
    identity_source[policy.name] = sha_file(policy)
    fingerprint = project.identity({"project":document,"implementation":identity_source})[:12].lower()
    case_id = f"wb_{model.doc['project_id']}_{fingerprint}"
    root = smp.CANDIDATES/case_id
    if root.exists():
        verified = verify(root)
        require(project.identity(document) == verified["model"]["project_sha256"], "Published project revision collision")
        return root
    src = (base/"atomic_ack.py").read_bytes()
    temporary = smp.CANDIDATES/f".wb_publish_{uuid4().hex}"
    temporary.mkdir()
    try:
        (temporary/"atomic_ack.py").write_bytes(src)
        (temporary/"config").mkdir()
        (temporary/"config/ack_case.toml").write_bytes(f"[numerical]\nmax_steps = {model.steps}\n".encode("ascii"))
        project.write_exclusive(temporary/MODEL,document)
        process_file = temporary/"PROCESS_INPUT.json"
        project.write_exclusive(process_file,model.inputs())
        process_pin = sha_file(process_file)
        temporary.joinpath("thermal").mkdir()
        project.write_exclusive(temporary/"thermal/STEP_EQUIVALENCE.json",model.rows())
        for filename,lines in native_release.thermal_decks(model).items():
            deck = temporary/"thermal"/filename
            save_lines(deck,lines)
            if build_dir is not None:
                require(deck.read_bytes() == (stage/"thermal"/filename).read_bytes(), f"Build versus publish APDL changed: {filename}")
        mesh = temporary/"NATIVE_MESH.json"
        inventory = model.inputs()["process"]
        project.write_exclusive(mesh,{k:inventory[k] for k in ("nodes","connectivity_1_based","mesh_sha256")})
        for filename, source in generated_scripts(base, baseline, sha_file(mesh)).items():
            if filename == native_release.ENGINE:
                source = runtime_inputs.bind_engine(source)
            (temporary/filename).write_text(source,encoding="utf-8",newline="\n")
        code = baseline["code"] | {p.relative_to(PROJECT).as_posix():sha_file(p) for p in
                                  (local/"__init__.py",local/"native.py",local/"project.py",policy)}
        science, zero, review = independent_reference(model,process_pin,code)
        with (temporary/"THERMAL_REFERENCE.npz").open("xb") as stream:
            np.savez_compressed(stream,temperature_K=science["temperature_K"],alpha=science["alpha"],
                zero_temperature_K=zero["temperature_K"],HGEN_W_m3=science["hgen_W_m3"],
                laser_energy_J=science["laser_energy_J"],time_s=np.array([r["right_s"] for r in model.rows()]))
        project.write_exclusive(temporary/REVIEW,review)
        pins = runtime_inputs.pins(base,baseline)
        for filename,pin in code.items():
            pins[str(PROJECT/filename)] = pin
        for card in document["materials"]:
            for item in card.get("cure",{}).get("law",{}).get("fit",{}).values():
                if isinstance(item,dict) and "path" in item:
                    pins[str(Path(item["path"]))] = item["sha256"]
        for item in document["baseline_evidence"]:
            pins[item["path"]] = item["sha256"]
        live = dict(pins)
        for p in temporary.rglob("*"):
            if p.is_file():
                pins[str(root/p.relative_to(temporary))] = sha_file(p)
        release = {"case_id":case_id,"version":case_id.upper()+"_R1","scope":case_id.upper()+"_SINGLE_RUN",
            "status":STATUS,"engineering_policy":smp.POLICY,"process_policy":POLICY,
            "closeout_policy":production_closeout.POLICY,"mode":document["mode"],"resources":model.resources,
            "backend":model.backend,"expected_solves":model.steps,"MAPDL_launches":0,"SOLVE_calls":0,
            "storage_class":"smoke","compact":True,"resume":None,"master":"run.inp",
            "window":{"first":1,"last":model.steps,"global_steps":model.steps},
            "model":{"payload_sha256":process_pin,"project_sha256":project.identity(document),
                     "mesh_sha256":model.definition.fingerprint()},"checkpoint_steps":list(model.checkpoints),
            "science_limits":native_model.LIMITS,"require_feedback_signal":review["resolved_feedback_signal_required"],
            "native_preflight_reference":runtime_inputs.readback(),"runtime_inputs":live,
            "dependency_boundary":{"source_kernel_release_sha256":sha_file(PROJECT/"config/program.json"),
                "native_APDL":"Verified new-project thermal decks only",
                "runtime_protection":"Signed live inputs checked before launch and after closure"},
            "code":code,"files":pins}
        project.write_exclusive(temporary/"OFFLINE_RELEASE.json",release)
        for p,pin in pins.items():
            sealed = Path(p)
            verified_sha(temporary/sealed.relative_to(root) if sealed.is_relative_to(root) else sealed,pin)
        request = native_release.request(temporary,release) | {"entry":str(root/"batch_entry.py"),
                      "release":str(root/"OFFLINE_RELEASE.json"),"project_id":document["project_id"],
                      "mode":document["mode"],"scientific_reference":str(root/REVIEW)}
        project.write_exclusive(temporary/"SINGLE_RUN_REQUEST.json",request)
        published_model=WorkbenchModel(project.read_project(temporary/MODEL),temporary)
        require(project.encoded(published_model.inputs()) == process_file.read_bytes(),
                "The immutable project snapshot failed to reproduce the published commands")
        planned_decks = tuple(temporary.joinpath("thermal").glob("*.inp"))
        require(sum(p.read_bytes().splitlines().count(b"SOLVE") for p in planned_decks)==model.steps,
                "The generated APDL SOLVE count differs from the physical clock")
        temporary.rename(root)
    finally:
        if temporary.exists():
            # Only remove this newly-created staging tree, with its resolved parent checked.
            require(temporary.resolve().parent == smp.CANDIDATES.resolve()
                    and temporary.name.startswith(".wb_publish_"), "Unexpected release staging location")
            shutil.rmtree(temporary)
    require(project.load_json(root/"SINGLE_RUN_REQUEST.json")["standalone_approval_json"] == native_release.approval(root,release),
            "Approval request differs from the installed published bytes")
    return root


def verify(root):
    root = project_path(root)
    release = project.load_json(root/"OFFLINE_RELEASE.json")
    require(root.parent == smp.CANDIDATES and root.name.startswith("wb_") and release["case_id"] == root.name
            and release["status"] == STATUS and release["engineering_policy"] == smp.POLICY
            and release["closeout_policy"] == production_closeout.POLICY and release["process_policy"] == POLICY
            and release["MAPDL_launches"] == release["SOLVE_calls"] == 0, "Not a signed workbench package")
    require((root/"thermal/run.inp").is_file(), "历史测试候选已退役，请重新编译和发布")
    for filename,pin in release["files"].items():
        verified_sha(Path(filename),pin)
    expected_inventory = {Path(p) for p in release["files"] if Path(p).is_relative_to(root)}
    require(expected_inventory | {root/"OFFLINE_RELEASE.json",root/"SINGLE_RUN_REQUEST.json"}
            == {p for p in root.rglob("*") if p.is_file()}, "A released candidate file was added or removed")
    expected = {Path(p) for p in release["files"] if Path(p).parent == root/"thermal" and Path(p).suffix == ".inp"}
    require(expected == set((root/"thermal").glob("*.inp")) and root/"thermal/run.inp" in expected,
            "The released command set changed")
    require(sum(p.read_bytes().splitlines().count(b"SOLVE") for p in expected) == release["expected_solves"],
            "The signed APDL SOLVE count changed")
    request = project.load_json(root/"SINGLE_RUN_REQUEST.json")
    require(request["standalone_approval_json"] == native_release.approval(root,release), "Approval request does not match release")
    load_model(root,release)
    return release


def run_signed(root, grant, digest, evidence):
    root = project_path(root)
    release = verify(root)
    require(evidence is not None, "Run requires an independent evidence directory")
    command = [sys.executable,"-I","-B","-X","utf8",str(root/"batch_entry.py"),"--native-coupled",
               "--approval-file",str(project_path(grant)),"--approval-sha256",digest,
               "--evidence-root",str(project_path(evidence))]
    return command


def status(root):
    root = project_path(root)
    release = project.load_json(root/"OFFLINE_RELEASE.json")
    pin = sha_file(root/"OFFLINE_RELEASE.json")
    key = sha256(f"{release['scope']}:{pin}".encode("ascii")).hexdigest().upper()
    claim_file = smp.CLAIMS/(key+".json")
    result = {"task":release["case_id"],"mode":release.get("mode","SIGNED_LEGACY"),
              "expected_solves":release["expected_solves"],"solves_converged":None,"committed_POST":0,
              "physical_time_s":None,"native_completion":"NOT_STARTED","science":"NOT_RUN",
              "engineering":"WAITING_FOR_FORMAL_START","start_occupied":claim_file.is_file()}
    if not claim_file.is_file():
        return result
    claim = project.load_json(claim_file)
    require(claim["release_sha256"] == pin and claim["scope"] == release["scope"], "Wrong launch claim identity")
    evidence = project_path(claim["evidence_root"])
    require(evidence.parent == smp.RUNS,"Unexpected native evidence location")
    receipt = evidence/"BATCH_NATIVE_RECEIPT.json"
    result.update(engineering="START_OCCUPIED", native_completion="LIVE_OR_FINAL_RECEIPT_PENDING", evidence=str(evidence))
    if receipt.is_file():
        report = project.load_json(receipt)
        result.update(receipt=str(receipt), native_completion=report.get("native_completion"),
                      engineering=report["status"], science=report.get("scientific_status"),
                      solves_converged=report.get("SOLVE_calls"),committed_POST=report.get("committed_steps",0),
                      checkpoints=report.get("recovery_points",[]),peak_controlled_bytes=report.get("peak_controlled_bytes"))
    work = Path(claim["work"]).resolve()
    from ansys_simulation_agent import storage
    require(work.is_relative_to(storage.storage_paths().mapdl_run_root), "Unexpected native work location")
    commits = sorted(work.glob("joint_commit[0-9][0-9][0-9].json"))
    if commits:
        current = project.load_json(commits[-1])
        step = current["physical_step"]
        require(current["creator_release_sha256"] == pin and current["status"] == "POST_ACK_COMMITTED", "Wrong joint commit lineage")
        result.update(committed_POST=step,physical_time_s=current["physical_time_s"], work=str(work),
                      remaining_physical_steps=release["expected_solves"]-step)
        entry = project.load_json(work/f"dual{step:03d}.json")
        result.update(active_elements=entry["active_elements"],max_active_temperature_K=entry["max_active_T_K"],
                      confirmed_solve_lower_bound=step)
        state = work/f"joint{step:03d}.npz"
        if state.is_file():
            with np.load(state,allow_pickle=False) as data:
                finite = data["alpha"][np.isfinite(data["alpha"])]
                result["mean_alpha"] = float(finite.mean()) if len(finite) else None
    samples = evidence/"RESOURCE_SAMPLES.jsonl"
    if samples.is_file():
        with samples.open("rb") as stream:
            stream.seek(max(0,samples.stat().st_size-8192))
            lines = stream.read(8192).split(b"\n")
        for line in reversed(lines[1:-1] if len(lines) > 2 else lines[:-1]):
            try:
                result["last_resource_sample"] = json.loads(line)
                break
            except ValueError:
                continue
    return result


def entry(root, options=None):
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_mutually_exclusive_group(required=True)
    choices.add_argument("--plan",action="store_true")
    choices.add_argument("--native-coupled",action="store_true")
    parser.add_argument("--approval-file")
    parser.add_argument("--approval-sha256")
    parser.add_argument("--evidence-root")
    args = parser.parse_args(options)
    root = project_path(root)
    smp.configure(root)
    release = verify(root)
    if args.plan:
        result = project.load_json(root/"SINGLE_RUN_REQUEST.json")
    else:
        grant = smp.approved_grant(root,release,args.approval_file,args.approval_sha256)
        require(grant.get("process_policy_approval") == POLICY and grant.get("production_closeout_policy") ==
                release["closeout_policy"] and args.evidence_root, "The real approval must bind both signed policies")
        spec = importlib.util.spec_from_file_location("signed_workbench_process",root/native_release.ENGINE)
        engine = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(engine)
        with smp.launch_lock():
            result = engine.run(root,release,grant,smp.Evidence(project_path(args.evidence_root)))
    print(project.encoded(result).decode("utf-8"),end="")
    return 0 if args.plan or result["status"] == "NATIVE_PROCESS_VERIFIED" else 2
