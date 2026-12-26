"""A material-point cure state machine with commit and offline restart."""

from dataclasses import asdict
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from ansys_simulation_agent.cure import kinetics, reaction_heat

from . import history, integrate, material
from .history import require, sha_file


HEX8 = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                 [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=float)
CENTROID = np.zeros((1, 3))
GAUSS8 = np.asarray(tuple(product((-1 / math.sqrt(3), 1 / math.sqrt(3)), repeat=3)))


def shape_weights(points):
    return (1 + points[:, None, :] * HEX8).prod(axis=-1) / 8


def atomic_npz(path, **arrays):
    """Publish a complete single file, without replacing an existing state or field."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        scratch = Path(stream.name)
        try:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            scratch.unlink()
            raise
    try:
        if os.name == "nt":
            os.rename(scratch, path)
        else:
            os.link(scratch, path)
    finally:
        scratch.unlink(missing_ok=True)
    return sha_file(path)


class Projection:
    """Trilinear nodal T mapped to one or eight independent states per HEX8."""

    def __init__(self, mesh, mapping="centroid", select_element_ids=None):
        require(mapping in {"centroid", "gauss8"}, f"Unsupported mapping: {mapping}")
        self.mesh = mesh
        self.mapping = mapping
        self.elements = np.arange(len(mesh.element_ids), dtype=np.int64)
        if select_element_ids is not None:
            requested = list(select_element_ids)
            require(requested and len(set(requested)) == len(requested)
                    and all(type(value) is int for value in requested), "Select distinct integer HEX8 IDs")
            self.elements = np.flatnonzero(np.isin(mesh.element_ids, requested))
            require(len(self.elements) == len(requested), "A requested material element does not exist")
        self.element_ids = mesh.element_ids[self.elements]
        self.conn = mesh.connectivity[self.elements]
        self.first_active_step = mesh.first_active_step[self.elements]
        self.material_ids = mesh.material_ids[self.elements]
        self.regions = mesh.regions[self.elements]
        self.axes = mesh.axes[self.elements]
        self.local = CENTROID.copy() if mapping == "centroid" else GAUSS8.copy()
        self.weights = shape_weights(self.local)
        nodes = mesh.node_xyz_m[self.conn]
        self.xyz_m = np.einsum("pk,ekd->epd", self.weights, nodes)
        volume = mesh.volume_m3[self.elements, None]
        if mapping == "gauss8":
            # 2x2x2 integration, all natural coordinates have unit quadrature weights.
            basis = 1 + self.local[:, None, :] * HEX8
            deriv = np.empty((8, 8, 3))
            for axis in range(3):
                deriv[:, :, axis] = HEX8[:, axis] * np.delete(basis, axis, axis=-1).prod(axis=-1) / 8
            self.volume_m3 = np.linalg.det(np.einsum("ekd,pkj->epdj", nodes, deriv))
            require(np.all(self.volume_m3 > 0)
                    and np.allclose(self.volume_m3.sum(axis=1), volume[:, 0], rtol=1e-9, atol=0),
                    "HEX8 quadrature weights disagree with positive declared element volume")
        else:
            self.volume_m3 = volume

    def temperatures(self, values):
        mesh = self.mesh
        require(values.dtype == np.float64 and values.shape == mesh.node_ids.shape
                and np.isfinite(values).all() and np.all(values > 0), "Expected finite, positive binary64 Kelvin data")
        corners = values[self.conn]
        if self.mapping == "centroid":
            return corners.mean(axis=1, keepdims=True)
        return np.einsum("pk,ek->ep", self.weights, corners)


class CureReplay:
    """A complete increment is committed only after all selected regions pass."""

    def __init__(self, projection, card, thermal_identity, controls=integrate.Controls()):
        self.points = projection
        self.controls = controls
        self.card = card
        self.bindings = {}
        for mat, region in sorted(set(zip(projection.material_ids.tolist(), projection.regions.tolist(), strict=True))):
            require((mat, region) in card.regions, f"No material card binding for thermal region {(mat, region)}")
            binding = card.regions[mat, region]
            selected = (projection.material_ids == mat) & (projection.regions == region)
            if binding.law:
                self.bindings[mat, region] = selected, binding
        shape = projection.xyz_m.shape[:2]
        self.alpha = np.full(shape, np.nan)
        self.reactive = np.zeros(shape[0], dtype=bool)
        for selected, binding in self.bindings.values():
            self.reactive[selected] = True
            self.alpha[selected & (projection.first_active_step == 0), :] = binding.initial_alpha
        self.completed = 0
        self.time_s = Fraction(0)
        self.total_heat_J = 0.0
        self.max_local_error = 0.0
        self.contract = {
            "schema": "PHASE3_CURE_REPLAY_V1",
            "thermal_archive_sha256": thermal_identity,
            "mesh_sha256": projection.mesh.fingerprint(),
            "material_card_sha256": card.sha256,
            "mapping": projection.mapping,
            "selection_sha256": sha256(projection.element_ids.astype("<i8").tobytes()).hexdigest().upper(),
            "controls": asdict(controls),
            "kernels": {Path(mod.__file__).name: sha_file(mod.__file__)
                        for mod in (history, integrate, material, kinetics, reaction_heat)}
                       | {Path(__file__).name: sha_file(__file__)},
        }

    def commit(self, frame):
        require(type(frame.step) is int and frame.step == self.completed + 1
                and isinstance(frame.left_s, Fraction) and isinstance(frame.right_s, Fraction)
                and frame.left_s == self.time_s and frame.right_s > frame.left_s,
                "Cure replay step or exact clock is not contiguous")
        points = self.points
        require(frame.active.dtype == bool
                and np.array_equal(frame.active, points.mesh.first_active_step <= frame.step), "Incompatible LIVE map")
        active = frame.active[points.elements]
        right = points.temperatures(frame.temperature_K)
        left = points.temperatures(frame.seed_K)
        dt = float(frame.right_s - frame.left_s)
        next_alpha = self.alpha.copy()
        rate = np.full_like(next_alpha, np.nan)
        heat_density = np.full_like(next_alpha, np.nan)
        step_heat = 0.0
        error = 0.0
        internal_step = dt
        for selected, binding in self.bindings.values():
            new = selected & (points.first_active_step == frame.step)
            next_alpha[new] = binding.initial_alpha
            ids = selected & active
            if not ids.any():
                continue
            previous = next_alpha[ids]
            updated, bound, substep = integrate.advance(binding.law, previous, left[ids], right[ids], dt,
                                                        self.controls)
            next_alpha[ids] = updated
            delta = updated - previous   # Birth alpha is starting state, never part of reaction increment.
            rate[ids] = binding.law.model.rate(right[ids], updated)
            require(np.isfinite(rate[ids]).all() and np.all(rate[ids] >= 0), "Cure endpoint rate invalid")
            if binding.heat is not None:
                density = binding.heat.volumetric_heat_generation_W_m3(binding.density_kg_m3, delta)
                require(np.isfinite(density).all() and np.all(density >= 0), "Invalid reaction heat increment")
                heat_density[ids] = density / dt
                step_heat += float(np.sum(density * points.volume_m3[ids]))
            error = max(error, bound)
            internal_step = min(internal_step, substep)
        require(math.isfinite(self.total_heat_J + step_heat), "Non-finite cumulative reaction heat")
        self.alpha = next_alpha
        self.completed = frame.step
        self.time_s = frame.right_s
        self.total_heat_J += step_heat
        self.max_local_error = max(self.max_local_error, error)
        return {"temperature_K": right, "seed_K": left, "active": active, "cure_rate_s_inv": rate,
                "reaction_heat_rate_W_m3": heat_density, "step_reaction_heat_J": step_heat,
                "max_local_alpha_error": error, "shortest_substep_s": internal_step}

    def save(self, path):
        meta = self.contract | {"completed": self.completed, "exact_time_s": str(self.time_s),
                                "total_heat_J": self.total_heat_J, "max_local_error": self.max_local_error}
        return atomic_npz(path, meta=json.dumps(meta, sort_keys=True), alpha=self.alpha)

    def restore(self, path, pin, *, exact_dt_s=None, last_step=None):
        require(self.completed == 0, "Restore must start from a fresh replay object")
        raw = Path(path).read_bytes()
        require(sha256(raw).hexdigest().upper() == pin, "SHA-256 mismatch in cure checkpoint")
        with np.load(BytesIO(raw), allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            state = data["alpha"]
        require(all(meta.get(key) == value for key, value in self.contract.items()),
                "Checkpoint identity, code, configuration or projection differs")
        completed, at = meta["completed"], Fraction(meta["exact_time_s"])
        require(type(completed) is int and completed > 0 and at > 0
                and (last_step is None or completed <= last_step)
                and (exact_dt_s is None or at == exact_dt_s * completed), "Checkpoint clock does not match the source")
        require(state.shape == self.alpha.shape and state.dtype == self.alpha.dtype, "Invalid checkpoint shape")
        expected = self.reactive & (self.points.first_active_step <= completed)
        require(np.isnan(state[~expected]).all(), "Inactive or inert material has cure state in checkpoint")
        for selected, binding in self.bindings.values():
            values = state[selected & expected]
            require(integrate.valid_state(values, binding.initial_alpha, binding.law.alpha_range),
                    "Invalid committed cure state")
        self.total_heat_J = material.number(meta["total_heat_J"], "checkpoint reaction heat")
        self.max_local_error = material.number(meta["max_local_error"], "checkpoint integration diagnostic")
        self.alpha = state
        self.time_s, self.completed = at, completed
