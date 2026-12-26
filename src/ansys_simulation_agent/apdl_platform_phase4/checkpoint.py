"""Atomic, identity-bound recovery of a committed thermochemical increment."""

from dataclasses import asdict
from contextlib import closing
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require, verified_sha
from ansys_simulation_agent.apdl_platform_phase3.replay import atomic_npz

from .engine import JointState, Ledger


SCHEMA = "APDL_PHASE4_JOINT_STATE_V1"
ARRAYS = ("temperature_K", "active", "born_step", "alpha", "alpha_at_birth",
          "alpha_rate_s_inv", "chemical_J_by_element")


def binding(coupler, *, thermal_input_sha256, dt, code_files):
    require(isinstance(dt, Fraction) and dt > 0 and isinstance(thermal_input_sha256, str)
            and len(thermal_input_sha256) == 64 and int(thermal_input_sha256, 16) >= 0
            and code_files, "A signed thermal input, exact time tick and code pins are required")
    return {"schema": SCHEMA, "thermal_input_sha256": thermal_input_sha256, "clock_dt_s": str(dt),
            "mesh_sha256": coupler.points.mesh.fingerprint(), "cure_material_sha256": coupler.card.sha256,
            "material_point_mapping": coupler.points.mapping, "internal_state": "ALPHA_ONLY",
            "policy": asdict(coupler.policy), "controls": asdict(coupler.controls), "code_sha256": dict(code_files)}


def identity(contract):
    payload = json.dumps(contract, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode("ascii")).hexdigest().upper()


def name(state):
    return f"joint{state.step:03d}.npz"


def save(path, *, state, contract, accepted):
    require(state.parent_identity == identity(contract) and state.step > 0 and accepted.state is state
            and accepted.source and accepted.diagnostics, "Checkpoint is missing accepted solver evidence")
    metadata = {"schema": SCHEMA, "contract": contract, "contract_sha256": identity(contract),
                "step": state.step, "physical_time_s": str(state.time_s), "ledger": asdict(state.ledger),
                "last_increment": asdict(accepted.energy_increment), "convergence": accepted.diagnostics,
                "thermal_source": accepted.source}
    return atomic_npz(path, metadata=json.dumps(metadata, ensure_ascii=True, allow_nan=False),
                      mapped_hgen_W_m3=accepted.mapped_hgen_W_m3, alpha_left=accepted.alpha_left,
                      reaction_energy_J_by_point=accepted.reaction_energy_J_by_point,
                      **{key: getattr(state, key) for key in ARRAYS})


def validate_state(state, coupler):
    p = coupler.points
    p.temperatures(state.temperature_K)
    expected = p.first_active_step <= state.step
    require(state.active.dtype == bool and np.array_equal(state.active, expected)
            and state.born_step.dtype.kind in "iu"
            and np.array_equal(state.born_step, np.where(expected, p.first_active_step, -1)),
            "Checkpoint activity and birth history disagree with the signed case")
    mask = expected & coupler.reactive
    for key in ("alpha", "alpha_at_birth", "alpha_rate_s_inv"):
        values = getattr(state, key)
        require(values.shape == coupler.alpha_shape and values.dtype == np.float64
                and np.isnan(values[~mask]).all() and np.isfinite(values[mask]).all(),
                f"Invalid checkpoint array: {key}")
    require((state.alpha_rate_s_inv[mask] >= 0).all(), "Invalid checkpoint rate")
    check = np.zeros(len(expected))
    for group, info in coupler.groups:
        selected = mask & group
        begin, end = state.alpha_at_birth[selected], state.alpha[selected]
        lo, hi = info.law.alpha_range
        require((begin == info.initial_alpha).all() and (end >= begin).all() and
                (end >= lo).all() and (end <= hi).all(), "Checkpoint cure/restart state out of bounds")
        if info.heat:
            delta = info.heat.volumetric_heat_generation_W_m3(info.density_kg_m3, end - begin)
            check[selected] = np.sum(delta * p.volume_m3[selected], axis=1)
    require(state.chemical_J_by_element.dtype == np.float64
            and state.chemical_J_by_element.shape == expected.shape
            and np.allclose(state.chemical_J_by_element, check, rtol=2e-10, atol=1e-15)
            and math.isclose(state.ledger.chemical_J, math.fsum(check), rel_tol=2e-10, abs_tol=1e-13),
            "Cumulative reaction energy does not reproduce alpha minus its own birth state")
    require(all(math.isfinite(value) for value in asdict(state.ledger).values())
            and state.ledger.reaction_J >= 0 and state.ledger.laser_J >= 0,
            "Invalid checkpoint heat ledger")


def restore(path, expected_sha256, *, contract, coupler, committed_step):
    """A production caller supplies the step and SHA from the official committed POST index."""
    return decode(Path(path).read_bytes(), expected_sha256, contract=contract, coupler=coupler,
                  committed_step=committed_step)


def decode(raw, expected_sha256, *, contract, coupler, committed_step):
    require(sha256(raw).hexdigest().upper() == expected_sha256, "Joint state SHA-256 mismatch")
    stamp = identity(contract)
    with np.load(BytesIO(raw), allow_pickle=False) as file:
        meta = json.loads(str(file["metadata"]))
        arrays = {key: file[key] for key in ARRAYS}
    require(meta["schema"] == SCHEMA and meta["contract"] == contract and meta["contract_sha256"] == stamp
            and meta["thermal_source"] and meta["convergence"], "Joint state identity or acceptance evidence differs")
    dt, time = Fraction(contract["clock_dt_s"]), Fraction(meta["physical_time_s"])
    require(type(committed_step) is int and type(meta["step"]) is int and committed_step > 0
            and meta["step"] == committed_step and time == committed_step * dt,
            "Only a complete and time-consistent, committed physical increment can be recovered")
    state = JointState(committed_step, time, **arrays, ledger=Ledger(**meta["ledger"]), parent_identity=stamp)
    validate_state(state, coupler)
    return state


def restore_native(manifest_path, manifest_pin, *, contract, coupler, committed_index, case):
    """Read a DPF-verified checkpoint from an independently verified final index."""
    from ansys_simulation_agent import storage
    from ansys_simulation_agent.apdl_platform_phase2.state import ack_events, files_for, locked_read, next_seed_hashes
    from ansys_simulation_agent.apdl_platform_smp.runner import CLAIMS, RUNS
    from ansys_simulation_agent.apdl_platform_smp.surface_run import vector
    from windows_path_guard import RootLease

    path = Path(manifest_path).absolute()
    require(path == path.resolve(strict=True) and path.parent.parent == storage.storage_paths().mapdl_run_root.resolve()
            and committed_index.get(str(path)) == manifest_pin["sha256"],
            "Recovery requires an indexed manifest in an official run directory")
    with closing(RootLease(path.parent)) as lease:
        manifest = locked_read(lease, path, manifest_pin, keep=True)
        data = json.loads(manifest)
        step = data["physical_step"]
        native = data["native_POST"]
        tag = f"{step:03d}"
        require(type(step) is int and step > 0 and path.name == f"joint_commit{tag}.json"
                and data["status"] == "POST_ACK_COMMITTED" and native["step"] == step
                and data["contract_sha256"] == identity(contract) and Path(native["work"]) == path.parent
                and tuple(native["work_identity"]) == lease.root.identity
                and set(native["files"]) == set(files_for(tag))
                and set(data["native_checkpoint"]) == {f"check{tag}.db", f"check{tag}.rth"},
                "Recovery requires an actual joint POST and protected DB/RTH checkpoint")
        claim_pin = native["claim"]
        claim_path = Path(claim_pin["path"])
        require(claim_path.parent == CLAIMS and claim_path == claim_path.resolve(strict=True),
                "The source claim is outside the official registry")
        with closing(RootLease(CLAIMS)) as registry:
            claim = json.loads(locked_read(registry, claim_path, {**claim_pin, "bytes": registry.check(claim_path).size}))
        event_file = Path(claim["evidence_root"]) / "LIFECYCLE.jsonl"
        require(event_file.parent.parent == RUNS and event_file == event_file.resolve(strict=True)
                and claim["state"] == "START_OCCUPIED_NON_RELEASABLE" and Path(claim["work"]) == path.parent
                and claim["release_sha256"] == data["creator_release_sha256"],
                "Checkpoint does not belong to the claimed original run")
        event_pin = committed_index.get(str(event_file))
        require(isinstance(event_pin, str), "Joint ACK log is unbound")
        verified_sha(event_file, event_pin)
        events = ack_events(event_file)
        for phase in ("PRE", "POST"):
            filename = f"g{phase.lower()}{tag}.ok"
            published = native["files"][filename]
            event = events.get((step, phase), {})
            require(published["role"] == f"PUBLISHED_{phase}_ACK" and event.get("final") == str(path.parent/filename)
                    and event.get("sha256") == published["sha256"] and event.get("identity") == published["identity"],
                    f"Strict {phase} ACK is not proven in the joint recovery source")
        state_name = f"joint{tag}.npz"
        pins = {**data["native_checkpoint"], **native["files"], state_name: data["joint_state"]}
        kept = {state_name, f"t{tag}.txt", f"live{tag}.txt", f"dual{tag}.json", f"gpre{tag}.ok", f"gpost{tag}.ok"}
        payloads = {}
        for filename, proof in pins.items():
            item = path.parent / filename
            require(item.parent == path.parent and committed_index.get(str(item)) == proof["sha256"],
                    "A joint checkpoint dependency is unbound")
            body = locked_read(lease, item, proof, keep=filename in kept)
            if filename in kept:
                payloads[filename] = body
        state = decode(payloads[state_name], data["joint_state"]["sha256"], contract=contract,
                       coupler=coupler, committed_step=step)
        ledger = json.loads(payloads[f"dual{tag}.json"])
        dpf = ledger["checkpoint"]["readback"]
        tick = float(Fraction(contract["clock_dt_s"]))
        require(ledger["physical_enthalpy_pass"] is True and ledger["step"] == step
                and ledger["physical_time_s"] == float(state.time_s) and data["physical_time_s"] == str(state.time_s)
                and ledger["reaction"]["cumulative"] == asdict(state.ledger)
                and ledger["reaction"]["accepted_joint_sha256"] == data["joint_state"]["sha256"]
                and dpf["APDL_temperature_matches_native_node_by_node"] is True and dpf["physical_step"] == step
                and dpf["physical_time_s"] == float(state.time_s)
                and dpf["nodes_matching"] == len(state.temperature_K)
                and (dpf["PrecKey"], dpf["result_set"], dpf["load_step"], dpf["substep"]) == (0, 1, 1, 1)
                and math.isclose(dpf["native_time_s"], tick, rel_tol=0, abs_tol=4*math.ulp(tick)),
                "The joint checkpoint lacks matching scientific and independent DPF proof")
        for filename, proof in data["native_checkpoint"].items():
            dpf_input = ledger["checkpoint"][Path(filename).suffix[1:]]
            require(all(dpf_input[key] == proof[key] for key in ("sha256", "bytes", "identity")),
                    "The independent DPF input differs from the committed file")
        raw_temp = vector(payloads[f"t{tag}.txt"], len(state.temperature_K))
        live = vector(payloads[f"live{tag}.txt"], len(state.active))
        require(np.array_equal(raw_temp.view("<u8"), state.temperature_K.view("<u8"))
                and np.isin(live, (-1., 1.)).all() and np.array_equal(live == 1., state.active)
                and all(payloads[f"g{side}{tag}.ok"].strip() == b"BALLOW=1" for side in ("pre", "post"))
                and next_seed_hashes(case, step+1, state.temperature_K, state.active) == data["next_seed_sha256"],
                "Native state or reproducible continuation seed differs from the committed checkpoint")
        return state
