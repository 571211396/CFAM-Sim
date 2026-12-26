"""Fixed-material thermal history interface and production surface-archive adapter."""

from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from ansys_simulation_agent.apdl_platform_smp.surface import SurfaceCase


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha_file(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest().upper()


def verified_sha(path, expected):
    actual = sha_file(path)
    require(actual == expected, f"SHA-256 mismatch: {path}")
    return actual


@dataclass(frozen=True)
class Mesh:
    node_ids: np.ndarray
    node_xyz_m: np.ndarray
    element_ids: np.ndarray
    connectivity: np.ndarray  # row indices, not external node identifiers
    material_ids: np.ndarray
    regions: np.ndarray
    axes: np.ndarray  # columns are material axes in global coordinates
    volume_m3: np.ndarray
    first_active_step: np.ndarray  # 0 for material present at the initial time

    def __post_init__(self):
        nodes, elements = len(self.node_ids), len(self.element_ids)
        for array in (self.node_ids, self.element_ids):
            require(array.ndim == 1 and array.dtype.kind in "iu" and len(array)
                    and np.all(array > 0) and len(np.unique(array)) == len(array),
                    "Node and element identifiers must be positive and unique")
        require(self.node_xyz_m.shape == (nodes, 3) and np.isfinite(self.node_xyz_m).all(),
                "Invalid node coordinates in metres")
        require(self.connectivity.shape == (elements, 8) and self.connectivity.dtype.kind in "iu"
                and np.all((self.connectivity >= 0) & (self.connectivity < nodes))
                and np.all(np.diff(np.sort(self.connectivity, axis=1), axis=1) > 0),
                "Invalid HEX8 node connectivity")
        require(self.material_ids.shape == (elements,) and self.material_ids.dtype.kind in "iu"
                and np.all(self.material_ids > 0) and self.regions.shape == (elements,)
                and self.regions.dtype.kind == "U" and np.all(self.regions != ""),
                "Explicit material and region assignments are required")
        require(self.axes.shape == (elements, 3, 3)
                and np.allclose(self.axes.transpose(0, 2, 1) @ self.axes, np.eye(3), rtol=0, atol=1e-10)
                and np.allclose(np.linalg.det(self.axes), 1, rtol=0, atol=1e-10),
                "Expected proper material coordinate frames")
        require(self.volume_m3.shape == (elements,) and np.isfinite(self.volume_m3).all()
                and np.all(self.volume_m3 > 0) and self.first_active_step.shape == (elements,)
                and self.first_active_step.dtype.kind in "iu" and np.all(self.first_active_step >= 0),
                "Invalid material volume or activation map")
        for array in (self.node_ids, self.node_xyz_m, self.element_ids, self.connectivity,
                      self.material_ids, self.regions, self.axes, self.volume_m3, self.first_active_step):
            array.setflags(write=False)

    def fingerprint(self):
        digest = sha256()
        for array in (self.node_ids, self.node_xyz_m, self.element_ids, self.connectivity,
                      self.material_ids, self.regions, self.axes, self.volume_m3, self.first_active_step):
            digest.update(repr((array.dtype.str, array.shape)).encode("ascii"))
            digest.update(np.ascontiguousarray(array).tobytes())
        return digest.hexdigest().upper()


@dataclass(frozen=True)
class Frame:
    step: int
    left_s: Fraction
    right_s: Fraction
    source_sample_s: Fraction
    seed_K: np.ndarray
    temperature_K: np.ndarray
    active: np.ndarray


class SurfaceArchive:
    """Adapter for the frozen, monotonically activated structured surface producer."""

    def __init__(self, record):
        self.record = record
        self.path = Path(record["archive"]["path"])
        self.steps = record["steps"]
        self.dt = Fraction(record["dt_exact_s"])
        self.identity = record["archive"]["sha256"]
        require(type(self.steps) is int and self.steps > 0 and self.dt > 0,
                "Invalid archive time domain")
        config = Path(record["case"]["path"])
        material = Path(record["thermal_material"]["path"])
        verified_sha(config, record["case"]["sha256"])
        verified_sha(material, record["thermal_material"]["sha256"])
        self.model = SurfaceCase(config, material_snapshot=material)
        model = self.model
        require(model.dt == self.dt and model.steps == self.steps
                and str(self.steps * self.dt) == record["duration_exact_s"],
                "Case and archive clocks differ")
        columns = [model.columns(step) for step in range(self.steps + 1)]
        first = np.searchsorted(columns, np.arange(1, model.nx + 1))
        require(np.all(np.diff(columns) >= 0) and np.max(first) <= self.steps,
                "The producer did not activate the full declared deposition")
        birth = np.zeros(model.ids.shape, dtype=np.int64)
        birth[model.nbase:] = first
        regions = np.where(birth.ravel() == 0, model.data["geometry"]["base_role"], "deposit")
        n_nodes, n_els = model.mesh.node_count, len(model.conn)
        self.mesh = Mesh(np.arange(1, n_nodes + 1), np.asarray(model.mesh.node_coordinates_m),
                         np.arange(1, n_els + 1), model.conn - 1, np.ones(n_els, dtype=np.int64),
                         regions, np.broadcast_to(model.axes, (n_els, 3, 3)),
                         model.volumes, birth.ravel())
        require(self.mesh.fingerprint() == record["mesh_sha256"], "Mesh identity differs from the seal")
        self.node_first = np.full(n_nodes, self.steps + 1, dtype=np.int64)
        np.minimum.at(self.node_first, self.mesh.connectivity.ravel(),
                      np.repeat(self.mesh.first_active_step, 8))

    @contextmanager
    def open(self):
        # Hash and parse the same open file. Selected member hashes also apply on resume.
        with self.path.open("rb") as stream:
            require(file_digest(stream, "sha256").hexdigest().upper() == self.identity,
                    f"Native thermal archive changed: {self.path}")
            stream.seek(0)
            with ZipFile(stream) as archive:
                raw_index = archive.read("SHA256_INDEX.json")
                require(sha256(raw_index).hexdigest().upper() == self.record["index_sha256"],
                        "The archive index differs from the seal")
                index = json.loads(raw_index)
                names = archive.namelist()
                require(len(names) == len(index) + 1 and len(set(names)) == len(names)
                        and set(names) - {"SHA256_INDEX.json"} == set(index),
                        "The archive index does not cover a unique set of members")
                yield archive, index

    def read(self, archive, index, member):
        name = self.record["field_prefix"] + "/" + member
        raw = archive.read(name)
        require(sha256(raw).hexdigest().upper() == index[name], f"Thermal member changed: {name}")
        return raw

    def frames(self, *, start=1, stop=None):
        stop = self.steps if stop is None else stop
        require(type(start) is int and type(stop) is int and 1 <= start <= stop <= self.steps,
                "Invalid thermal replay window")
        with self.open() as (archive, index):
            if start == 1:
                previous = np.full(len(self.mesh.node_ids), self.model.initial)
            else:
                previous = self._decode(archive, index, start - 1)[0].temperature_K.copy()
            for step in range(start, stop + 1):
                frame, ledger = self._decode(archive, index, step)
                born_nodes = self.node_first == step
                previous[born_nodes] = self.model.birth
                require(np.array_equal(frame.seed_K, previous)
                        and ledger["new_node_ids"] == self.mesh.node_ids[born_nodes].tolist(),
                        f"Temperature inheritance or birth initialization differs at step {step}")
                previous = frame.temperature_K.copy()
                yield frame

    def _decode(self, archive, index, step):
        tag = self.model.tag(step)
        raw = self.read(archive, index, f"field{tag}.npz")
        ledger = json.loads(self.read(archive, index, f"dual{tag}.json"))
        require(ledger["step"] == step
                and ledger["field_sha256"] == sha256(raw).hexdigest().upper()
                and ledger["actual_live"] is True and ledger["physical_enthalpy_pass"] is True
                and ledger["physical_time_s"] == float(step * self.dt),
                f"Thermal ledger and field disagree at step {step}")
        for phase in ("pre", "post"):
            require(self.read(archive, index, f"g{phase}{tag}.ok").strip() == b"BALLOW=1",
                    f"Missing committed {phase.upper()} ACK at step {step}")
        left, right = (step - 1) * self.dt, step * self.dt
        sample = self.model.sample(step, self.model.heat_phase)
        require(ledger["source_sample_s"] == float(sample), f"Ledger source clock differs: {step}")
        with np.load(BytesIO(raw), allow_pickle=False) as blob:
            end, seed, active = (blob[key] for key in ("temperature_K", "seed_K", "active"))
            for key, value in (("physical_time_s", right), ("interval_left_s", left),
                               ("source_sample_time_s", sample)):
                observed = blob[key]
                require(observed.shape == () and observed.dtype == np.float64
                        and float(observed) == float(value), f"Thermal clock differs at {step}: {key}")
        for values in (end, seed):
            require(values.shape == self.mesh.node_ids.shape and values.dtype == np.float64
                    and np.isfinite(values).all() and np.all(values > 0),
                    f"Invalid binary64 Kelvin field at {step}")
            values.setflags(write=False)
        births = self.mesh.first_active_step
        require(active.dtype == bool and np.array_equal(active, births <= step)
                and ledger["active_elements"] == int(active.sum())
                and ledger["birth_elements"] == int(np.count_nonzero(births == step)),
                f"Native LIVE or birth ledger differs at step {step}")
        active.setflags(write=False)
        return Frame(step, left, right, sample, seed, end, active), ledger
