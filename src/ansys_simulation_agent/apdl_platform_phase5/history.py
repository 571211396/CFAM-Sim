"""Read the Phase 4 final evidence index and map accepted Gauss8 histories."""

from dataclasses import dataclass
from fractions import Fraction
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, verified_sha
from ansys_simulation_agent.apdl_platform_phase4 import checkpoint, release
from ansys_simulation_agent.apdl_platform_phase4_native import adiabatic
from ansys_simulation_agent.apdl_platform_smp import runner as smp


@dataclass(frozen=True)
class Increment:
    step: int
    left_s: Fraction
    right_s: Fraction
    seed_K: np.ndarray
    temperature_K: np.ndarray
    active: np.ndarray
    born_step: np.ndarray
    alpha_left: np.ndarray
    alpha: np.ndarray
    alpha_at_birth: np.ndarray
    alpha_rate_s_inv: np.ndarray
    source: str
    joint_sha256: str
    ledger: dict


def matching_mesh(thermal, structural):
    """Index maps thermal rows to the explicit structural ordering by node and cell ID."""
    node = {value: i for i, value in enumerate(thermal.node_ids)}
    cell = {value: i for i, value in enumerate(thermal.element_ids)}
    require(set(node) == set(structural.node_ids) and set(cell) == set(structural.element_ids),
            "Noncoincident meshes require a separately validated projection")
    n = np.array([node[value] for value in structural.node_ids])
    e = np.array([cell[value] for value in structural.element_ids])
    require(np.array_equal(thermal.node_xyz_m[n], structural.node_xyz_m)
            and np.array_equal(thermal.node_ids[thermal.connectivity[e]], structural.node_ids[structural.connectivity])
            and all(np.array_equal(getattr(thermal, k)[e], getattr(structural, k))
                    for k in ("material_ids", "regions", "axes", "volume_m3", "first_active_step")),
            "Structural topology, corner/integration ordering, birth, region or material axes differ")
    return n, e


def reordered(frame, order):
    n, e = order
    return Increment(frame.step, frame.left_s, frame.right_s, frame.seed_K[n], frame.temperature_K[n],
                     frame.active[e], frame.born_step[e], frame.alpha_left[e], frame.alpha[e],
                     frame.alpha_at_birth[e], frame.alpha_rate_s_inv[e], frame.source,
                     frame.joint_sha256, frame.ledger)


def checked_json(path, pins):
    return json.loads(checked_bytes(path, pins))


def checked_bytes(path, pins):
    from hashlib import sha256
    key = str(path)
    require(key in pins and path.resolve(strict=True) == path, f"Unindexed or redirected accepted source: {path}")
    blob = path.read_bytes()
    require(sha256(blob).hexdigest().upper() == pins[key], f"Accepted source changed: {path}")
    return blob


class CommittedHistory:
    """Select physical POST commits, never solver-attempt slots, from a bound final archive."""

    def __init__(self, candidate, run, acceptance_index, acceptance_sha256):
        self.candidate, self.run = project_path(candidate), project_path(run)
        acceptance = project_path(acceptance_index)
        verified_sha(acceptance, acceptance_sha256)
        accepted = json.loads(acceptance.read_bytes())["files"]
        require(self.candidate.parent == smp.CANDIDATES and self.run.parent == smp.RUNS, "Invalid native registries")
        self.index_path = self.run/"NATIVE_EVIDENCE_SHA256_INDEX.json"
        self.pins = checked_json(self.index_path, accepted)["files"]
        source_path = self.candidate/"OFFLINE_RELEASE.json"
        if str(source_path) not in accepted:
            offline = [Path(name) for name in accepted if Path(name).name == "PHASE4_FILES_SHA256.json"]
            require(len(offline) == 1, "Original Phase 4 candidate requires its bound offline index")
            release_pins = checked_json(offline[0], accepted)["files"]
            relative = source_path.relative_to(smp.CANDIDATES.parents[1]).as_posix()
            accepted[str(source_path)] = release_pins[relative]
        self.release = checked_json(source_path, accepted)
        self.source_sha256 = accepted[str(source_path)]
        receipt_path = self.run/"BATCH_NATIVE_RECEIPT.json"
        accepted.setdefault(str(receipt_path), self.pins.get(str(receipt_path)))
        self.receipt = checked_json(receipt_path, accepted)
        self.receipt_sha256 = accepted[str(receipt_path)]
        require(self.receipt["data_integrity"] is True
                and self.receipt["scientific_status"] == "SHORT_WINDOW_JOINT_SCIENCE_VERIFIED"
                and self.receipt["native_completion"] == "WINDOW_COMPLETE"
                and self.receipt["claim"]["binding"]["release_sha256"] == self.source_sha256
                and self.receipt["claim"]["binding"]["scope"] == self.release["scope"],
                "Native receipt does not establish accepted thermochemical science for this release")
        self.work = Path(self.receipt["work"])
        require(self.work == self.work.resolve(strict=True)
                and self.work.parent == storage.storage_paths().mapdl_run_root.resolve(strict=True),
                "Thermochemical source escaped the protected runtime root")
        # The parser consumes the very files named by the signed Phase 4 release.
        self.trial = "trial_plan" in self.release
        if self.trial:
            required = ("thermal/mesh.npz", "cure.toml", "coupling.toml")
        else:
            required = ("case.toml", "materials/track.toml", "cure.toml", "coupling.toml")
        for name in required:
            path = self.candidate/name
            verified_sha(path, self.release["files"][str(path)])
        if self.trial:
            self.coupler = adiabatic.load_model(self.candidate, self.release)
            self.steps = tuple(self.receipt["progress"]["committed_physical_steps"])
        else:
            _, self.coupler = release.load_model(self.candidate, self.release)
            self.steps = tuple(self.receipt["progress"]["committed_POST_steps"])
        self.contract = checked_json(self.run/"JOINT_CONTRACT.json", self.pins)
        self.dt = Fraction(self.contract["clock_dt_s"])
        self.mesh = self.coupler.points.mesh
        require(self.steps and self.steps == tuple(range(self.steps[0], self.steps[-1]+1))
                and self.mesh.fingerprint() == self.contract["mesh_sha256"]
                and self.coupler.points.mapping == self.contract["material_point_mapping"] == "gauss8",
                "An ordered committed Gauss8 archive is required")
        self.identity = checkpoint.identity({"receipt": self.receipt_sha256,
                                             "evidence": accepted[str(self.index_path)], "release": self.source_sha256})

    def frame(self, step):
        require(type(step) is int and step in self.steps, "Physical increment is not jointly committed")
        tag = f"{step:03}"
        commit = self.work/f"joint_commit{tag}.json"
        meta = checked_json(commit, self.pins)
        path = self.work/f"joint{tag}.npz"
        blob = checked_bytes(path, self.pins)
        pin = self.pins[str(path)]
        require(meta["joint_state"]["sha256"] == pin, "JOINT manifest and protected native state differ")
        right = step*self.dt
        left = right-self.dt
        require(Fraction(meta["physical_time_s"]) == right, "Physical clock mismatch in joint commit")
        state = checkpoint.decode(blob, pin, contract=self.contract, coupler=self.coupler, committed_step=step)
        with np.load(BytesIO(blob), allow_pickle=False) as data:
            alpha_left = data["alpha_left"]
        if self.trial:
            slot = meta["native_accepted_slot"]
            trial_path = self.work/f"trial{slot:03}.json"
            checked_bytes(trial_path, self.pins)
            require(meta["state"] == "COUPLED_PHYSICAL_POST_COMMITTED" and meta["step"] == step
                    and meta["source_trial"]["sha256"] == self.pins[str(trial_path)],
                    "The archived trial was not accepted for this physical increment")
            seed = (np.full(len(self.mesh.node_ids), self.release["trial_plan"]["initial_K"], dtype=float)
                    if step == 1 else self.frame(step-1).temperature_K)
            ack = self.work/f"gpost{slot:03}.ok"
        else:
            require(meta["status"] == "POST_ACK_COMMITTED" and meta["physical_step"] == meta["native_POST"]["step"] == step
                    and meta["creator_release_sha256"] == self.source_sha256
                    and meta["contract_sha256"] == checkpoint.identity(self.contract),
                    "Joint manifest is not a completed POST from this run")
            with np.load(BytesIO(checked_bytes(self.work/f"field{tag}.npz", self.pins)), allow_pickle=False) as field:
                seed = field["seed_K"]
                require(np.array_equal(field["temperature_K"], state.temperature_K)
                        and np.array_equal(field["active"], state.active)
                        and float(field["physical_time_s"]) == float(right), "APDL and joint thermal fields differ")
            ack = self.work/f"gpost{tag}.ok"
            require(meta["native_POST"]["files"][ack.name]["sha256"] == self.pins[str(ack)],
                    "The actual published ACK differs from the joint manifest")
        require(checked_bytes(ack, self.pins).strip() == b"BALLOW=1", "Protected native POST ACK absent")
        reactive = np.isfinite(state.alpha)
        require(seed.dtype == np.float64 and seed.shape == state.temperature_K.shape
                and np.isfinite(seed).all() and np.all(seed > 0)
                and alpha_left.dtype == np.float64 and alpha_left.shape == state.alpha.shape
                and np.isnan(alpha_left[~reactive]).all() and np.isfinite(alpha_left[reactive]).all()
                and np.all(state.alpha[reactive] >= alpha_left[reactive]), "Invalid joint parent state")
        new = self.mesh.first_active_step == step
        require(np.array_equal(alpha_left[new], state.alpha_at_birth[new], equal_nan=True),
                "New material did not begin at its committed birth alpha")
        return Increment(step, left, right, seed, state.temperature_K, state.active, state.born_step, alpha_left,
                         state.alpha, state.alpha_at_birth, state.alpha_rate_s_inv, self.identity, pin, meta_ledger(state))


def meta_ledger(state):
    from dataclasses import asdict
    return asdict(state.ledger)
