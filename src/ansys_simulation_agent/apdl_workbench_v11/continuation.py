"""Publish a bounded, same-thread native replay of a formal variable-clock checkpoint."""

import argparse
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase2 import decks
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase6 import native_release
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.surface import save_lines
from ansys_simulation_agent.apdl_workbench import native, project

from . import recovery


STATUS = "OFFLINE_PREPARED_WORKBENCH_V11_VARIABLE_CLOCK_CONTINUATION"
POLICY = "WORKBENCH_V11_NATIVE_VARIABLE_CLOCK_CHECKPOINT_OVERLAP_V1"
SCIENCE = "NATIVE_VARIABLE_CLOCK_RECOVERY_WINDOW_EQUIVALENT"
SOURCE = "RECOVERY_SOURCE.json"
ENTRY = native.ENTRY.replace("apdl_workbench.native", "apdl_workbench_v11.continuation")
OVERLAP_LIMITS = {"temperature_K": 5e-6, "initial_temperature_K": 5e-6, "alpha": 1e-8, "alpha_rate_s_inv": 1e-7,
                  "point_reaction_J": 1e-8, "increment_ledger_J": 5e-8, "cumulative_ledger_J": 5e-8}
ENGINE_IMPORTS = (
    ("from ansys_simulation_agent.apdl_workbench.native import load_model, read_reference, WORKER",
     "from ansys_simulation_agent.apdl_workbench.native import read_reference, WORKER\n"
     "from ansys_simulation_agent.apdl_workbench_v11.continuation import load_model"),
    ("from signed_workbench_window import ProcessWindow",
     "from ansys_simulation_agent.apdl_workbench_v11.continuation import resume_window as ProcessWindow"),
    ('operator.joint.step == release["expected_solves"]', "operator.joint.step == operator.last"),
    ('report["committed_steps"] = operator.joint.step',
     'report["committed_global_step"] = operator.joint.step\n'
     '                    report["committed_steps"] = operator.joint.step - release["window"]["first"] + 1'),
)


def engine_bytes(raw):
    text = raw.decode("ascii")
    for old, new in ENGINE_IMPORTS:
        require(text.count(old) == 1, f"Original guarded engine adapter marker changed: {old}")
        text = text.replace(old, new)
    require(text.count("FULL_PROCESS_JOINT_SCIENCE_VERIFIED") == 2, "Original engine status markers changed")
    return text.replace("FULL_PROCESS_JOINT_SCIENCE_VERIFIED", SCIENCE).encode("ascii")


def load_source(binding):
    from .result_access import NativeThermal

    req = {"candidate", "evidence", "index_sha256", "checkpoint_step", "last_step", "checkpoint_commit_sha256"}
    require(set(binding) == req, "An exact native source and checkpoint scope are required")
    source = NativeThermal(binding["candidate"], binding["evidence"], binding["index_sha256"])
    require(source.model.doc["mode"] in project.CURE_MODES and source.metadata["structure_input_ready"],
            "Joint recovery verification requires a complete, safely drained native thermal–cure overlap source")
    first, last = binding["checkpoint_step"], binding["last_step"]
    require(type(first) is int and type(last) is int and first in source.model.checkpoints and
            first < last <= source.count and last - first <= 12, "Use a bounded native overlap window of up to 12 later steps")
    commit = source.work / f"joint_commit{first:03d}.json"
    require(source.pins[str(commit)] == binding["checkpoint_commit_sha256"], "The selected POST checkpoint changed")
    state, coupler = recovery.restore(source, first)
    require(state.step == first and source.series[first]["born_elements"] == int(source.model.interval(first+1).born.sum()),
            "Continuation birth boundary differs from the original trace")
    return source, state, coupler


def window_decks(model, first, last):
    original = tuple(model.checkpoints)
    model.checkpoints = tuple(sorted({first, last}))
    try:
        result = {"model.inp": list(model.solid_deck())}
        for step in range(first, last + 1):
            result.update(model.commands(step))
        result["run.inp"] = decks.master_deck([model.tag(i) for i in range(first, last+1)], last, True) + ["/EXIT,NOSAVE"]
    finally:
        model.checkpoints = original
    return result


def source_pins(source, start, end):
    p = source.candidate
    files = {str(p/name): sha_file(p/name) for name in ("batch_entry.py", "OFFLINE_RELEASE.json")}
    files[str(source.evidence/"NATIVE_EVIDENCE_SHA256_INDEX.json")] = source.identity
    for step in range(start, end + 1):
        for name in (f"joint_commit{step:03d}.json", f"joint{step:03d}.npz", f"field{step:03d}.npz", f"nhgen{step:03d}.txt", f"dual{step:03d}.json"):
            path = str(source.work/name)
            files[path] = source.pins[path]
    for path, pin in source.pins.items():
        if Path(path).parent == source.evidence or Path(path).suffix == ".bin":
            files[path] = pin
    for name in source.chain[start-1]["native_checkpoint"]:
        path = str(source.work / name)
        files[path] = source.pins[path]
    return files


def review_overlap(source, state, accepted, receipt, *, limits=OVERLAP_LIMITS):
    """Compare the new computed state and ledgers before allowing its POST ACK."""
    import io

    index = state.step - 1
    stamp = f"{state.step:03d}"
    original = source.frame(index)
    row = source.series[index]
    model = source.model
    live_node, live_elem = original.selection()
    reactive = np.isfinite(original.fields["alpha"].data)
    with np.load(io.BytesIO(source.read(source.work/f"field{stamp}.npz")), allow_pickle=False) as field:
        seed = field["seed_K"]
        born = field["born"]
    with np.load(io.BytesIO(source.read(source.work/f"joint{stamp}.npz")), allow_pickle=False) as chemical:
        at_birth = chemical["alpha_at_birth"]
        born_step = chemical["born_step"]
        point_heat = chemical["reaction_energy_J_by_point"]
        left = chemical["alpha_left"]
    np.testing.assert_array_equal(state.active, original.active)
    np.testing.assert_array_equal(state.born_step, born_step)
    np.testing.assert_array_equal(state.alpha_at_birth, at_birth)
    np.testing.assert_array_equal(np.isfinite(state.alpha), reactive)
    np.testing.assert_array_equal(born, model.interval(state.step).born)
    require(str(state.time_s) == row["physical_time_s"], "Recovered physical clock differs")
    policy = model.coupler(source.model_input_sha256).policy
    applied = source.read_applied_hgen(state.step)
    require(np.allclose(receipt["native_hgen"], applied, rtol=policy.load_readback_relative,
                        atol=policy.load_readback_abs_W_m3), "Recovered native HGEN differs")

    def delta(a, b):
        return float(np.max(np.abs(a-b), initial=0.))

    errors = {"temperature_K": delta(state.temperature_K[live_node], original.fields["temperature"].data[live_node]),
              "initial_temperature_K": delta(receipt["seed_K"][live_node], seed[live_node]),
              "alpha": max(delta(state.alpha[reactive], original.fields["alpha"].data[reactive]),
                           delta(accepted.alpha_left[reactive], left[reactive])),
              "alpha_rate_s_inv": delta(state.alpha_rate_s_inv[reactive], original.fields["alpha_rate"].data[reactive]),
              "point_reaction_J": delta(accepted.reaction_energy_J_by_point[live_elem], point_heat[live_elem]),
              "increment_ledger_J": max(abs(v-row["increment"][k]) for k,v in asdict(accepted.energy_increment).items()),
              "cumulative_ledger_J": max(abs(v-row["cumulative"][k]) for k,v in asdict(state.ledger).items())}
    require(all(v <= limits[k] for k,v in errors.items()), f"Same-thread variable-clock recovery comparison failed: {errors}")
    return {"step":state.step, "physical_time_s":str(state.time_s), "errors":errors, "limits":limits,
            "comparison":"PRIOR_NATIVE_FORMAL_POST_SAME_THREAD", "original_commit_sha256":source.pins[str(source.work/f"joint_commit{stamp}.json")]}


def load_model(root, release):
    source, state, coupler = load_source(release["resume"])
    source.model.steps = release["window"]["last"]
    source.model.checkpoints = tuple(release["checkpoint_steps"])
    source.model.recovery_inputs = (source, state)
    return source.model, coupler


def resume_window(model, work, rows, limit, logs, worker, release, release_sha, coupler, contract, reference):
    from signed_workbench_window import ProcessWindow

    source, state = model.recovery_inputs

    class Resume(ProcessWindow):
        def accept_post(self, monitor, path, data, pin, row):
            timing = super().accept_post(monitor,path,data,pin,row)
            report = review_overlap(source,self.pending.state,self.pending,{"seed_K":self.seed,"native_hgen":self.native["nhgen"][0]})
            path = self.work/f"overlap{self.step:03d}.json"
            project.write_exclusive(path,report)
            monitor.publish(path,"PENDING_SAME_THREAD_RECOVERY_COMPARISON")
            self.overlaps.append(report)
            return timing

        def final_science(self):
            start = release["window"]["first"]
            require(len(self.records) == len(self.receipts) == self.joint.step == self.last and
                    len(self.recovery_points) == len(self.case.checkpoints) and
                    [r["step"] for r in self.overlaps] == list(range(start, self.last+1)),
                    "New formal recovery POST, same-thread overlap or DPF evidence is incomplete")
            return {"origin_index_sha256":source.identity, "initial_joint_commit_sha256":release["resume"]["checkpoint_commit_sha256"],
                    "native_recovery_steps":self.last-start+1, "physical_window":[start,self.last],
                    "final_physical_time_s":str(self.joint.time_s), "cumulative_energy_J":asdict(self.joint.ledger),
                    "overlap_estimates":self.overlaps}

    result = Resume(model,work,rows[:model.steps],limit,logs,worker,release,release_sha,coupler,contract,reference)
    require(result.joint.parent_identity == state.parent_identity, "The recovered material or material history contract differs")
    result.joint, result.step = state, state.step + 1
    result.records = [row["native_POST"] | {"commit_sha256":source.pins[str(source.work/f"joint_commit{i:03d}.json")]}
                      for i,row in enumerate(source.chain[:state.step],1)]
    result.receipts = list(source.series[:state.step])
    result.overlaps = []
    return result


def request(root, release):
    return native_release.request(root,release) | {"window":release["window"],"source":release["resume"],"overlap_limits":OVERLAP_LIMITS}


def publish(source, checkpoint_step, last):
    binding = {"candidate":str(source.candidate),"evidence":str(source.evidence),"index_sha256":source.identity,
               "checkpoint_step":checkpoint_step,"last_step":last,
               "checkpoint_commit_sha256":source.pins[str(source.work/f"joint_commit{checkpoint_step:03d}.json")]}
    source, _, _ = load_source(binding)
    base = native.verify(source.candidate)
    first = checkpoint_step + 1
    from . import result_access, structure
    from ansys_simulation_agent.apdl_workbench import results
    adapters = tuple(Path(module.__file__).resolve() for module in
                     (sys.modules[__name__],recovery,result_access,structure,results))
    local_pins = {str(p):sha_file(p) for p in adapters}
    stamp = project.identity({"source":binding,"policies":OVERLAP_LIMITS,"adapters":local_pins})[:12].lower()
    case = "wb11_resume_" + stamp
    root = smp.CANDIDATES / case
    root.mkdir(exist_ok=False)
    (root/"thermal").mkdir()
    (root/"config").mkdir()
    keep = ("atomic_ack.py",native.WINDOW,native.WORKER,"NATIVE_MESH.json","THERMAL_REFERENCE.npz")
    for name in keep:
        (root/name).write_bytes((source.candidate/name).read_bytes())
    (root/"config/ack_case.toml").write_bytes(f"[numerical]\nmax_steps = {last}\n".encode("ascii"))
    (root/"batch_entry.py").write_bytes(ENTRY.encode("ascii"))
    (root/native_release.ENGINE).write_bytes(engine_bytes((source.candidate/native_release.ENGINE).read_bytes()))
    project.write_exclusive(root/SOURCE,binding)
    project.write_exclusive(root/"thermal/STEP_EQUIVALENCE.json",source.model.rows())
    for name, lines in window_decks(source.model,first,last).items():
        save_lines(root/"thermal"/name,lines)
    release = base | {"case_id":case,"version":case.upper()+"_R1","scope":case.upper()+"_SINGLE_RUN","status":STATUS,
              "process_policy":POLICY,"expected_solves":last-first+1,"window":{"first":first,"last":last,"global_steps":source.count},
              "python":str(Path(sys.executable).resolve()),
              "checkpoint_steps":sorted({first,last}),"resume":binding,"overlap_limits":OVERLAP_LIMITS,
              "files":base["files"] | local_pins | source_pins(source,checkpoint_step,last) |
                      {str(p):sha_file(p) for p in root.rglob("*") if p.is_file()}}
    project.write_exclusive(root/"OFFLINE_RELEASE.json",release)
    project.write_exclusive(root/"SINGLE_RUN_REQUEST.json",request(root,release))
    verify(root)
    return root


def verify(root):
    root = project_path(root)
    release = project.load_json(root/"OFFLINE_RELEASE.json")
    require(root.parent == smp.CANDIDATES and root.name == release["case_id"] and root.name.startswith("wb11_resume_")
            and release["status"] == STATUS and release["process_policy"] == POLICY and release["overlap_limits"] == OVERLAP_LIMITS
            and release["resume"] == project.load_json(root/SOURCE), "Invalid signed continuation envelope")
    pins = release["files"]
    expected = {Path(p) for p in pins if Path(p).is_relative_to(root)}
    require(expected | {root/"OFFLINE_RELEASE.json",root/"SINGLE_RUN_REQUEST.json"} ==
            {p for p in root.rglob("*") if p.is_file()}, "Continuation package inventory differs")
    for name, pin in pins.items():
        verified_sha(name,pin)
    source, state, _ = load_source(release["resume"])
    first, last = state.step + 1, release["resume"]["last_step"]
    base = native.verify(source.candidate)
    require(all(release[k] == base[k] for k in ("code","model","science_limits","resources","backend","engineering_policy","closeout_policy",
                                               "native_preflight_reference","storage_class","master"))
            and release["python"] == str(Path(sys.executable).resolve())
            and release["window"] == {"first":first,"last":last,"global_steps":source.count}
            and release["expected_solves"] == last-first+1 and release["MAPDL_launches"] == release["SOLVE_calls"] == 0
            and release["checkpoint_steps"] == sorted({first,last}), "Continuation changes scientific or engineering policy")
    actual = {p.name:p.read_text("ascii").splitlines() for p in (root/"thermal").glob("*.inp")}
    require(actual == window_decks(source.model, first, last)
            and sum(lines.count("SOLVE") for lines in actual.values()) == release["expected_solves"]
            and project.encoded(project.load_json(root/"thermal/STEP_EQUIVALENCE.json")) == project.encoded(source.model.rows())
            and (root/native_release.ENGINE).read_bytes() == engine_bytes((source.candidate/native_release.ENGINE).read_bytes())
            and project.load_json(root/"SINGLE_RUN_REQUEST.json") == request(root,release), "Continuation driver or approval differs")
    return release


def argv(candidate, grant, digest, evidence):
    root = project_path(candidate)
    verify(root)
    return [sys.executable,"-I","-B","-X","utf8",str(root/"batch_entry.py"),"--native-coupled",
            "--approval-file",str(project_path(grant)),"--approval-sha256",digest,"--evidence-root",str(project_path(evidence))]


def entry(root):
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan",action="store_true")
    mode.add_argument("--native-coupled",action="store_true")
    for key in ("approval-file","approval-sha256","evidence-root"):
        cli.add_argument("--"+key)
    args = cli.parse_args()
    root = project_path(root)
    smp.configure(root)
    release = verify(root)
    if args.plan:
        result = request(root,release)
    else:
        grant = smp.approved_grant(root,release,args.approval_file,args.approval_sha256)
        require(grant.get("process_policy_approval") == POLICY and grant.get("production_closeout_policy") == release["closeout_policy"]
                and args.evidence_root, "The native continuation needs a separate user grant bound to the recovery and closeout policies")
        spec = importlib.util.spec_from_file_location("signed_v11_continuation",root/native_release.ENGINE)
        engine = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(engine)
        with smp.launch_lock():
            result = engine.run(root,release,grant,smp.Evidence(project_path(args.evidence_root)))
    print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))
    return 0 if args.plan or result["status"] == "NATIVE_PROCESS_VERIFIED" else 2
