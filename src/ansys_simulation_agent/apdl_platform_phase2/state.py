"""Commit and replay absolute-step checkpoints for stateless thermal rebuilds."""

from contextlib import ExitStack, closing
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path

import numpy as np

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_bpr_r2.reader import protected_input
from ansys_simulation_agent.apdl_bpr_r3.channel import atomic_bytes
from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_smp.evidence import read_handle, sha
from ansys_simulation_agent.apdl_platform_smp.runner import CLAIMS, RUNS
from ansys_simulation_agent.apdl_platform_smp.surface import need, num
from ansys_simulation_agent.apdl_platform_smp.surface_run import vector


SCHEMA = "APDL_THERMAL_REBUILD_COMMITTED_CHECKPOINT_V1"
MAX_MANIFEST = 32 * 1024**2
MAX_FILE = 512 * 1024**2
TOTALS = ("source_J", "birth_J", "convection_J", "capacity_J")
IDENTITY = ("step", "physical_time_s", "source_sample_s", "active_elements", "birth_elements",
            "new_node_ids", "beam_face_integrals", "physical_enthalpy_pass", "quasi_steady")
ENERGY = ("source_J", "source_cumulative_J", "birth_J", "birth_cumulative_J", "theta1_convection_J",
          "theta1_convection_cumulative_J", "centroid_sensible_enthalpy_J", "physical_enthalpy_residual_J",
          "physical_enthalpy_denominator_J", "physical_enthalpy_relative",
          "physical_enthalpy_limit", "endpoint_Cp_capacity_balance_diagnostic_J")


def files_for(tag):
    return (f"t{tag}.txt", f"live{tag}.txt", f"field{tag}.npz", f"dual{tag}.json",
            f"gpre{tag}.ok", f"gpost{tag}.ok")


def encode(value):
    return (json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")


def digest(data):
    return hashlib.sha256(data).hexdigest().upper()


def totals(controller):
    return {key: getattr(controller, key) for key in TOTALS}


def next_seed(case, step, temperature, before):
    """Reproduce the published APDL seed for an absolute physical increment."""
    live = case.active(case.columns(step)).ravel()
    existing = np.unique(case.conn[before])
    born = np.setdiff1d(np.unique(case.conn[live & ~before]), existing, assume_unique=True)
    seed = temperature.copy()
    seed[born-1] = case.birth
    return seed, live, born


def next_seed_hashes(case, step, previous, before):
    if step > case.steps:
        return {}
    seed, _, _ = next_seed(case, step, previous, before)
    tag = case.tag(step)
    text = "".join(f"IC,{i},TEMP,{num(value)}\n" for i, value in enumerate(seed, 1))
    return {f"seed{tag}.inp": digest(text.encode("ascii")),
            f"tunif{tag}.inp": digest(f"TUNIF,{num(seed.mean())}\n".encode("ascii"))}


def restore_increment(controller, row, payload):
    """Replay frozen scientific checks and advance only an authenticated committed step."""
    tag = row["tag"]
    temp_name, live_name, field_name, ledger_name, pre_name, post_name = files_for(tag)
    step = controller.step
    need(row["step"] == step and controller.case.tag(step) == tag,
         "Committed step order differs from the signed physical clock")
    for ack in (pre_name, post_name):
        need(payload(ack).strip() == b"BALLOW=1", f"Missing committed ACK: {tag}")
    raw = payload(field_name)
    ledger = json.loads(payload(ledger_name))
    need(ledger["field_sha256"] == digest(raw), f"Ledger does not identify its field: {tag}")
    with np.load(BytesIO(raw), allow_pickle=False) as field:
        temperature, seed, active = (field[name] for name in ("temperature_K", "seed_K", "active"))
        need(float(field["physical_time_s"]) == row["right_s"] == float(step*controller.case.dt)
             and float(field["interval_left_s"]) == row["left_s"] == float((step-1)*controller.case.dt)
             and float(field["source_sample_time_s"]) == ledger["source_sample_s"],
             f"Invalid physical clock at {tag}")
    native = vector(payload(temp_name), controller.case.mesh.node_count)
    state = vector(payload(live_name), len(controller.case.conn))
    expected_seed, expected_live, born = next_seed(controller.case, step, controller.previous, controller.before)
    need(temperature.dtype == np.dtype("<f8") and seed.dtype == np.dtype("<f8")
         and np.array_equal(native.view("<u8"), temperature.view("<u8")) and active.dtype == bool
         and np.isin(state, (-1., 1.)).all() and np.array_equal(state == 1., active)
         and np.array_equal(active, expected_live) and np.array_equal(seed, expected_seed),
         f"Native result, live mask or temperature inheritance differs at {tag}")
    controller.current, controller.seed, controller.new_nodes = active, seed, born
    fresh = controller.source_and_energy(row, temperature)
    need(fresh["physical_enthalpy_pass"] and all(fresh[key] == ledger[key] for key in IDENTITY)
         and all(math.isclose(fresh[key], ledger[key], rel_tol=1e-13, abs_tol=1e-11) for key in ENERGY)
         and fresh["roi_max_C"] == ledger["roi_max_C"],
         f"Frozen scientific replay disagrees with the committed ledger at {tag}")
    controller.receipts.append(fresh)
    controller.previous, controller.before = temperature, active
    controller.step += 1
    return fresh


def published(monitor, name):
    path = monitor.work / name
    _, identity, size, pin, role = monitor.publications[path]
    return {"identity": identity, "bytes": size, "sha256": pin, "role": role}


def committed_record(monitor, case, step, claim_proof):
    tag = case.tag(step)
    pins = {name: published(monitor, name) for name in files_for(tag)}
    need(pins[f"gpost{tag}.ok"]["role"] == "PUBLISHED_POST_ACK"
         and pins[f"gpre{tag}.ok"]["role"] == "PUBLISHED_PRE_ACK",
         f"Commit must follow strict POST publication at {tag}")
    return {"step": step, "work": str(monitor.work), "work_identity": monitor.boundary.root.identity,
            "claim": {key: claim_proof[key] for key in ("path", "sha256", "identity")}, "files": pins}


def commit_checkpoint(monitor, controller, model, release_sha, records):
    """Publish only after the signed ACK transaction committed and DPF matched."""
    step = controller.step - 1
    tag = controller.case.tag(step)
    need(step == len(records) and records[-1]["step"] == step, "Checkpoint history is not contiguous")
    native = {f"check{tag}.{ext}": published(monitor, f"check{tag}.{ext}") for ext in ("db", "rth")}
    seed = next_seed_hashes(controller.case, step+1, controller.previous, controller.before)
    seed_pins = {name: published(monitor, name) for name in seed}
    need(all(seed_pins[name]["sha256"] == expected for name, expected in seed.items()),
         "Published recovery seed does not match the accepted thermal state")
    payload = encode({"schema": SCHEMA, "status": "POST_ACK_COMMITTED", "model": model,
        "creator_release_sha256": release_sha, "completed_step": step,
        "global_time_exact_s": str(step*controller.case.dt), "accumulators": totals(controller),
        "records": records, "native_checkpoint": native, "next_seed": seed_pins})
    need(len(payload) <= MAX_MANIFEST, "Checkpoint manifest exceeds its bound")
    target = monitor.work / f"resume{tag}.json"
    monitor.check()
    monitor.event_stream.flush()
    os.fsync(monitor.event_stream.fileno())
    atomic_bytes(target, payload)
    proof = monitor.publish(target, "COMMITTED_THERMAL_RECOVERY_POINT", digest(payload))
    monitor.lifecycle_event("THERMAL_RECOVERY_POINT_COMMITTED", step=step, sha256=proof["sha256"])
    return {"path": str(target), **proof}


def locked_read(lease, path, pin, *, keep=True, cap=MAX_FILE):
    with protected_input(lease, path, cap) as (handle, proof):
        need(tuple(pin["identity"]) == proof.identity and pin["bytes"] == proof.size,
             f"Committed file identity changed: {path.name}")
        raw, actual = read_handle(lease.api, handle, proof.size, retain_bytes=keep)
        need(actual == pin["sha256"] and lease.check(path).identity == proof.identity,
             f"Committed file digest changed: {path.name}")
    return raw


def ack_events(path):
    """A torn last record after a crash cannot add another committed step."""
    from windows_path_guard import RootLease

    accepted = {}
    with closing(RootLease(path.parent)) as lease, protected_input(lease, path, 64*1024**2) as (handle, proof):
        raw, _ = read_handle(lease.api, handle, proof.size, retain_bytes=True)
        need(lease.check(path).identity == proof.identity, "Published ACK log was replaced")
    for line in raw.splitlines(keepends=True):
        if not line.endswith(b"\n"):
            break
        row = json.loads(line)
        if row.get("event") == "ACK_STRICT_PUBLICATION_COMPLETE" and row.get("phase") in ("PRE", "POST"):
            key = row["step"], row["phase"]
            need(key not in accepted, "A committed ACK is ambiguous in the source log")
            accepted[key] = row
    return accepted


def read_checkpoint(path, expected_sha, model, controller, *, allow_final=False, observe=None):
    """Restore strictly from the checkpoint pinned by the fresh release or parent receipt."""
    from windows_path_guard import RootLease

    work_root = storage.storage_paths().mapdl_run_root.resolve()
    path = Path(path).absolute()
    need(path.parent.parent == work_root and path == path.resolve(strict=True),
         "Checkpoint must be an actual file in the controlled local run root")
    with ExitStack() as stack:
        lease = stack.enter_context(closing(RootLease(path.parent)))
        with protected_input(lease, path, MAX_MANIFEST) as (handle, proof):
            raw, actual = read_handle(lease.api, handle, proof.size, retain_bytes=True)
            need(actual == expected_sha and lease.check(path).identity == proof.identity,
                 "Recovery manifest digest or identity changed")
        state = json.loads(raw)
        step = state["completed_step"]
        records = state["records"]
        limit = controller.case.steps if allow_final else controller.case.steps-1
        need(state["schema"] == SCHEMA and state["status"] == "POST_ACK_COMMITTED" and state["model"] == model
             and type(step) is int and 1 <= step <= limit and step == len(records)
             and state["global_time_exact_s"] == str(step*controller.case.dt)
             and path.name == f"resume{controller.case.tag(step)}.json" and Path(records[-1]["work"]) == path.parent,
             "The committed checkpoint has the wrong model, location or step")
        origins = {}
        for record in records:
            current = controller.step
            tag = controller.case.tag(current)
            work = Path(record["work"])
            need(type(record["step"]) is int and record["step"] == current and work.parent == work_root
                 and work == work.resolve(strict=True) and set(record["files"]) == set(files_for(tag)),
                 "Recovered work or scientific file identities are invalid")
            if work not in origins:
                origin = stack.enter_context(closing(RootLease(work)))
                claim_path = project_path(record["claim"]["path"])
                need(claim_path.parent == CLAIMS and sha(claim_path) == record["claim"]["sha256"],
                     "The source run claim changed")
                claim_lease = stack.enter_context(closing(RootLease(CLAIMS)))
                cp = claim_lease.check(claim_path)
                claim = json.loads(locked_read(claim_lease, claim_path, {**record["claim"], "bytes": cp.size}))
                evidence = project_path(claim["evidence_root"])
                need(claim["state"] == "START_OCCUPIED_NON_RELEASABLE" and Path(claim["work"]) == work
                     and evidence.parent == RUNS, "Source claim does not bind this run")
                events = ack_events(evidence/"LIFECYCLE.jsonl")
                origins[work] = origin, record["claim"], claim, events
            origin, claim_pin, _, events = origins[work]
            need(tuple(record["work_identity"]) == origin.root.identity and record["claim"] == claim_pin,
                 "Committed source directory or claim changed")
            pins = record["files"]
            for phase in ("PRE", "POST"):
                name = f"g{phase.lower()}{tag}.ok"
                ack = events.get((current, phase), {})
                need(pins[name]["role"] == f"PUBLISHED_{phase}_ACK" and ack.get("final") == str(work/name)
                     and ack.get("identity") == pins[name]["identity"] and ack.get("sha256") == pins[name]["sha256"],
                     f"Recovery proof has no strictly committed {phase} ACK")
            def payload(name):
                return locked_read(origin, work / name, pins[name])
            result = restore_increment(controller, controller.rows[current-1], payload)
            if observe is not None:
                observe(controller, result)
        tag = controller.case.tag(step)
        _, _, creator_claim, _ = origins[path.parent]
        need(creator_claim["release_sha256"] == state["creator_release_sha256"],
             "Recovery checkpoint does not belong to its creator release")
        need(set(state["native_checkpoint"]) == {f"check{tag}.db", f"check{tag}.rth"},
             "Recovery checkpoint must include the native database and results")
        last = records[-1]
        ledger = json.loads(locked_read(lease, path.parent / f"dual{tag}.json", last["files"][f"dual{tag}.json"]))
        readback = ledger["checkpoint"]["readback"]
        need(readback["APDL_temperature_matches_native_node_by_node"] is True
             and readback["physical_step"] == step and readback["physical_time_s"] == float(step*controller.case.dt)
             and (readback["PrecKey"], readback["result_set"], readback["substep"], readback["load_step"]) == (0, 1, 1, 1)
             and math.isclose(readback["native_time_s"], float(controller.case.dt), rel_tol=0, abs_tol=4*math.ulp(float(controller.case.dt))),
             "The original checkpoint did not pass independent DPF readback")
        for name, pin in state["native_checkpoint"].items():
            role = Path(name).suffix[1:]
            need(all(ledger["checkpoint"][role][key] == pin[key] for key in ("sha256", "identity", "bytes")),
                 f"Recovery snapshot conflicts with the DPF input: {name}")
            locked_read(lease, path.parent / name, pin, keep=False)
        seed = next_seed_hashes(controller.case, step+1, controller.previous, controller.before)
        need(set(seed) == set(state["next_seed"]) and set(totals(controller)) == set(state["accumulators"])
             and all(math.isclose(value, state["accumulators"][key], rel_tol=1e-13, abs_tol=1e-11)
                     for key, value in totals(controller).items()), "Checkpoint replay has a different cumulative state")
        for name, pin in state["next_seed"].items():
            need(pin["sha256"] == seed[name], f"Recovery seed differs: {name}")
            locked_read(lease, path.parent / name, pin, keep=False)
    return state
