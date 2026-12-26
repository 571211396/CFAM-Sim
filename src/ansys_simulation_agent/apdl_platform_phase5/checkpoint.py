"""Immutable structural checkpoints for state-reconstructed linear elasticity."""

from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_platform_phase3.replay import atomic_npz
from ansys_simulation_agent.apdl_platform_phase4.checkpoint import identity
from .mechanics import HistoryState


SCHEMA = "APDL_PHASE5_RECONSTRUCTED_ELASTIC_CHECKPOINT_V1"


def save(path, mechanics):
    state = mechanics.state
    require(state is not None and state.step > 0, "No accepted mechanics endpoint")
    metadata = {"schema": SCHEMA, "contract_sha256": identity(mechanics.contract),
                "step": state.step, "time_s": str(state.time_s), "released": state.released,
                "upstream_joint_sha256": state.upstream_sha256}
    return atomic_npz(path, metadata=json.dumps(metadata, allow_nan=False), **state.arrays)


def restore(path, pin, mechanics, frame):
    """Use the independently identified thermochemical commit for the same physical step."""
    require(mechanics.state is None, "Restore into a fresh structural analysis")
    payload = Path(path).read_bytes()
    require(sha256(payload).hexdigest().upper() == pin, "Structural checkpoint fingerprint differs")
    with np.load(BytesIO(payload), allow_pickle=False) as state:
        meta = json.loads(str(state["metadata"]))
        fields = {k: state[k] for k in state.files if k != "metadata"}
    require(meta["schema"] == SCHEMA and meta["contract_sha256"] == identity(mechanics.contract)
            and frame.source == mechanics.source and type(meta["step"]) is int and meta["step"] == frame.step
            and Fraction(meta["time_s"]) == frame.right_s and meta["upstream_joint_sha256"] == frame.joint_sha256,
            "Checkpoint does not identify the exact accepted thermal, chemical and mechanical contracts")
    plantilla = mechanics._new_state().arrays
    require(fields.keys() == plantilla.keys()
            and all(fields[k].shape == v.shape and fields[k].dtype == v.dtype for k, v in plantilla.items()),
            "Incomplete structural checkpoint array contract")
    active = fields["mechanical_active"]
    released = mechanics.schedule.release_s is not None and frame.right_s >= mechanics.schedule.release_s
    require(type(meta["released"]) is bool and meta["released"] == released
            and np.array_equal(fields["born_step"], frame.born_step) and np.all(~active | frame.active)
            and np.array_equal(fields["temperature_K"], frame.temperature_K)
            and np.array_equal(fields["alpha"], frame.alpha, equal_nan=True)
            and np.array_equal(fields["birth_alpha"], frame.alpha_at_birth, equal_nan=True)
            and np.array_equal(fields["alpha_rate_s_inv"], frame.alpha_rate_s_inv, equal_nan=True),
            "Structural checkpoint activity, chemistry or fixture state differs")
    for e in np.flatnonzero(frame.active):
        require(Fraction(fields["birth_time_s"][e]) <= frame.left_s, "Invalid mechanical birth time")
        if active[e]:
            require(Fraction(fields["birth_time_s"][e]) <= Fraction(fields["formation_time_s"][e]) <= frame.right_s,
                    "Invalid mechanical formation time")
    require(all(np.isfinite(fields[k][active]).all() and np.isnan(fields[k][~active]).all() for k in
                ("reference_temperature_K", "reference_alpha", "reference_u_m", "kinematic", "reference",
                 "total", "thermal", "chemical", "elastic", "stress_Pa")), "Incomplete structural reference fields")
    recovered = HistoryState(meta["step"], frame.right_s, frame.joint_sha256, meta["released"], fields)
    effective = frame.alpha.copy()
    for e in np.flatnonzero(active):
        if np.isnan(effective[e]).all():
            effective[e] = mechanics.cards[e].reference_alpha
    check = mechanics.response(recovered, frame.step, frame.right_s, "CHECKPOINT_REBUILT", frame.temperature_K, effective)
    for key, value, tolerance in (
        ("displacement_m", check.displacement_m, 1e-12), ("reaction_N", check.reaction_N, 1e-8),
        ("stress_Pa", check.stress_Pa, 1e-3), ("kinematic", check.kinematic_strain, 1e-12),
        ("reference", check.reference_strain, 1e-12), ("total", check.total_strain, 1e-12),
        ("thermal", check.thermal_strain, 1e-12), ("chemical", check.chemical_strain, 1e-12),
        ("elastic", check.elastic_strain, 1e-12),
    ):
        require(np.allclose(fields[key], value, rtol=0., atol=tolerance, equal_nan=True),
                f"Checkpoint does not reconstruct {key}")
    mechanics.state = recovered
    return check
