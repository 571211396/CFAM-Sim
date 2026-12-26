"""Reconstructible small-strain HEX8 mechanics with element-wise stress formation."""

from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace
import sys
import tomllib
import warnings

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from ansys_simulation_agent.apdl_platform.paths import V31
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file
from ansys_simulation_agent.apdl_platform_phase3.replay import Projection
from ansys_simulation_agent.apdl_platform_phase4.checkpoint import identity
from .material import strain_transform


def legacy_mechanics():
    if str(V31) not in sys.path:
        sys.path.insert(0, str(V31))
    import paths_local  # Resolve the existing, frozen APDL and HEX8 helpers.
    import thermoelastic
    return thermoelastic


@dataclass(frozen=True)
class Schedule:
    clamped: tuple
    released: tuple = ()
    release_s: Fraction | None = None
    release_max_K: float | None = None
    release_max_delta_alpha: float | None = None

    @classmethod
    def load(cls, path):
        body = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        require(body["schema"] == "APDL_PHASE5_STRUCTURE_SCHEDULE_V1" and body["units"] == "SI",
                "Invalid SI mechanics schedule")
        time = Fraction(body["release_s"]) if "release_s" in body else None
        clamped, released = tuple(body["clamped"]), tuple(body.get("released", ()))
        require(clamped and ((time is None and not released) or (time is not None and time >= 0 and released)),
                "Release requires an exact time and a complete replacement constraint set")
        maximum_K, maximum_a = body.get("release_max_K"), body.get("release_max_delta_alpha")
        require((maximum_K is None or np.isfinite(maximum_K) and maximum_K > 0)
                and (maximum_a is None or np.isfinite(maximum_a) and maximum_a >= 0)
                and (time is not None or maximum_K is None and maximum_a is None), "Invalid release guards")
        return cls(clamped, released, time, maximum_K, maximum_a)

    def signature(self):
        return identity({**asdict(self), "release_s": None if self.release_s is None else str(self.release_s)})


@dataclass
class HistoryState:
    step: int
    time_s: Fraction
    upstream_sha256: str
    released: bool
    arrays: dict

    def copy(self):
        return HistoryState(self.step, self.time_s, self.upstream_sha256, self.released,
                            {name: data.copy() for name, data in self.arrays.items()})


@dataclass
class Response:
    step: int
    time_s: Fraction
    role: str
    mechanical_active: np.ndarray
    fixed: dict
    displacement_m: np.ndarray
    reaction_N: np.ndarray
    temperature_at_points_K: np.ndarray
    effective_alpha: np.ndarray
    compliance_local: np.ndarray
    kinematic_strain: np.ndarray
    reference_strain: np.ndarray
    total_strain: np.ndarray
    elastic_strain: np.ndarray
    thermal_strain: np.ndarray
    chemical_strain: np.ndarray
    stress_Pa: np.ndarray
    free_residual_N: float


class Mechanics:
    """Temperature and chemistry are prescribed. Material points stay independent."""

    def __init__(self, mesh, library, schedule, source_identity):
        self.mesh = mesh
        self.points = Projection(mesh, "gauss8")
        self.cards = [library.for_element(i, r) for i, r in zip(mesh.material_ids, mesh.regions, strict=True)]
        self.schedule, self.source = schedule, source_identity
        self.contract = {"mechanics": "REBUILT_ELASTIC_GAUSS8_V1", "thermal_source": source_identity,
                         "mesh": mesh.fingerprint(), "materials": library.identity, "schedule": schedule.signature()}
        self.geometry = SimpleNamespace(coordinates_m=mesh.node_xyz_m, connectivity=mesh.connectivity)
        self.legacy = legacy_mechanics()
        self.contract["implementation"] = {
            path.name: sha_file(path) for path in (Path(__file__), Path(__file__).with_name("material.py"),
                                                    Path(__file__).with_name("history.py"),
                                                    Path(self.legacy.__file__))
        }
        self.transforms = {}
        self.state = None

    @cached_property
    def b_matrices(self):
        return np.array([[self.legacy.brick(q, self.mesh.node_xyz_m[row])[1] for q in self.points.local]
                         for row in self.mesh.connectivity])

    def _new_state(self):
        n, e = len(self.mesh.node_ids), len(self.mesh.element_ids)
        fields = {
            "born_step": np.full(e, -1, dtype=np.int64),
            "mechanical_active": np.zeros(e, dtype=bool),
            "birth_time_s": np.full(e, "", dtype="U96"),
            "formation_time_s": np.full(e, "", dtype="U96"),
            "birth_temperature_K": np.full((e,8), np.nan),
            "birth_alpha": np.full((e,8), np.nan),
            "birth_u_m": np.full((e,8,3), np.nan),
            "birth_observed_nodes": np.zeros((e,8), dtype=bool),
            "reference_temperature_K": np.full((e,8), np.nan),
            "reference_alpha": np.full((e,8), np.nan),
            "reference_u_m": np.full((e,8,3), np.nan),
            "reference_observed_nodes": np.zeros((e,8), dtype=bool),
            "temperature_K": np.full(n, np.nan),
            "alpha": np.full((e,8), np.nan),
            "alpha_rate_s_inv": np.full((e,8), np.nan),
            "displacement_m": np.zeros((n,3)),
            "reaction_N": np.zeros((n,3)),
        }
        for name in ("kinematic", "reference", "total", "thermal", "chemical", "elastic", "stress_Pa"):
            fields[name] = np.full((e,8,6), np.nan)
        return HistoryState(0, Fraction(0), "", False, fields)

    def _nodes(self, mask):
        nodes = np.zeros(len(self.mesh.node_ids), dtype=bool)
        nodes[self.mesh.connectivity[mask]] = True
        return nodes

    def _check_parent(self, state, frame):
        a = state.arrays
        expected = self.mesh.first_active_step <= frame.step
        require(frame.source == self.source and frame.step == state.step+1 and state.time_s == frame.left_s
                and frame.right_s > frame.left_s and np.array_equal(frame.active, expected)
                and np.array_equal(frame.born_step, np.where(expected, self.mesh.first_active_step, -1)),
                "Structural parent, physical clock or activation identity differs from accepted input")
        prior = a["born_step"] >= 0
        require(np.array_equal(frame.alpha_left[prior], a["alpha"][prior], equal_nan=True)
                and np.array_equal(frame.alpha_at_birth[prior], a["birth_alpha"][prior], equal_nan=True)
                and np.allclose(frame.seed_K[self._nodes(prior)], a["temperature_K"][self._nodes(prior)],
                                rtol=0, atol=1e-10), "Joint inherited temperature or alpha differs from the previous frame")

    def _transform(self, e):
        basis = self.mesh.axes[e]
        key = tuple(basis.ravel())
        if key not in self.transforms:
            self.transforms[key] = strain_transform(basis)
        return self.transforms[key]

    def response(self, state, step, time, role, T, alpha):
        a = state.arrays
        live = a["mechanical_active"].copy()
        present = self._nodes(live)
        pts = self.points.temperatures(T)
        u = np.zeros((len(T), 3))
        r = np.zeros_like(u)
        shape = (*pts.shape, 6)
        absolute, tref, total, elastic, thermal, chemical, stress = [np.full(shape, np.nan) for _ in range(7)]
        compliance = np.full((*pts.shape, 6, 6), np.nan)
        f = np.zeros(u.size)
        fixed = {}
        m = np.where(live)[0]
        residual = 0.
        if len(m):
            fixed = self.legacy.prescribed(self.geometry, present,
                                           self.schedule.released if state.released else self.schedule.clamped)
            self.legacy.check_rigid_modes(self.geometry, live, fixed)
            all_dofs = (3*self.mesh.connectivity[m,:,None] + np.arange(3)).reshape(len(m), 24)
            free = np.setdiff1d(np.unique(all_dofs), sorted(fixed), assume_unique=True)
            u.ravel()[sorted(fixed)] = [fixed[d] for d in sorted(fixed)]
            entries = np.empty((len(m),24,24))
            for i, (e, dofs) in enumerate(zip(m, all_dofs, strict=True)):
                tr, card = self._transform(e), self.cards[e]
                b = self.b_matrices[e]
                tref[e] = b @ a["reference_u_m"][e].ravel()
                k, work = np.zeros((24,24)), np.zeros(24)
                for q, w in enumerate(self.points.volume_m3[e]):
                    c = compliance[e,q] = card.compliance(pts[e,q], alpha[e,q])
                    d = tr.T @ np.linalg.inv(c) @ tr
                    thermal[e,q] = np.linalg.solve(tr, np.r_[card.thermal_strain(
                        pts[e,q], a["reference_temperature_K"][e,q]), 0., 0., 0.])
                    chemical[e,q] = np.linalg.solve(tr, np.r_[card.chemical_strain(
                        alpha[e,q], a["reference_alpha"][e,q]), 0., 0., 0.])
                    bg = b[q]
                    k += (bg.T @ d @ bg)*w
                    work += (bg.T @ d @ (tref[e,q]+thermal[e,q]+chemical[e,q]))*w
                entries[i] = k
                f[dofs] += work
            K = coo_matrix((entries.ravel(), (np.repeat(all_dofs,24,axis=1).ravel(),
                                             np.tile(all_dofs,(1,24)).ravel())), shape=(u.size,u.size)).tocsr()
            if len(free):
                with warnings.catch_warnings():
                    warnings.simplefilter("error", MatrixRankWarning)
                    u.ravel()[free] = spsolve(K[free][:,free], (f - K @ u.ravel())[free])
            internal = K @ u.ravel()
            r[:] = (internal-f).reshape(u.shape)
            residual = float(np.max(np.abs(r.ravel()[free]), initial=0.))
            require(np.isfinite(u).all() and np.isfinite(r).all()
                    and residual <= max(1e-9, 1e-8*max(np.max(np.abs(internal)),np.max(np.abs(f)))),
                    "Independent structural force equilibrium not established")
            for e, dofs in zip(m, all_dofs, strict=True):
                absolute[e] = self.b_matrices[e] @ u.ravel()[dofs]
                total[e] = absolute[e] - tref[e]
                elastic[e] = total[e] - (thermal[e] + chemical[e])
                tr = self._transform(e)
                for q in range(8):
                    stress[e,q] = tr.T @ np.linalg.solve(compliance[e,q], tr @ elastic[e,q])
        return Response(step, time, role, live, fixed, u, r, pts, alpha.copy(), compliance, absolute, tref,
                        total, elastic, thermal, chemical, stress, residual)

    def advance(self, frame, *, event_sink=None):
        state = self._new_state() if self.state is None else self.state.copy()
        self._check_parent(state, frame)
        a = state.arrays
        left, right = frame.left_s, frame.right_s
        start, end = frame.alpha_left.copy(), frame.alpha.copy()
        T_left = self.points.temperatures(frame.seed_K)
        T_right = self.points.temperatures(frame.temperature_K)
        events = {right: []}
        newborn = np.flatnonzero(frame.active & (a["born_step"] < 0))
        if len(newborn):
            events[left] = events.get(left, [])
        formation = []
        for e in np.flatnonzero(frame.active):
            card = self.cards[e]
            if np.isnan(start[e]).all() and card.gel_alpha is None:
                start[e] = end[e] = card.reference_alpha
            require(np.isfinite(start[e]).all() and np.isfinite(end[e]).all()
                    and np.all(start[e] >= card.alpha_bounds[0]) and np.all(end[e] <= card.alpha_bounds[1])
                    and np.all(end[e] >= start[e]), "Structural material alpha domain exceeded")
            low, high = card.temperature_bounds_K
            require(min(T_left[e].min(), T_right[e].min()) >= low
                    and max(T_left[e].max(), T_right[e].max()) <= high,
                    "Structural material temperature domain exceeded")
            if a["mechanical_active"][e]:
                continue
            g = card.gel_alpha
            if g is None or np.all(start[e] >= g):
                formed = left
            elif np.all(end[e] >= g):
                mask = start[e] < g
                fraction = float(np.max((g-start[e,mask])/(end[e,mask]-start[e,mask])))
                formed = left + (right-left)*Fraction(str(fraction))
            else:
                continue
            formation.append((formed, e))
        # A simultaneous crossing of a uniform material can differ by a few
        # binary64 ULPs across natural coordinates. Merge only roundoff-sized
        # separations, using the latest member of each group.
        rounding = (right-left)*Fraction(32, 2**52)
        group = []
        for time, element in sorted(formation):
            if group and time-group[0][0] > rounding:
                events.setdefault(group[-1][0], []).extend(e for _, e in group)
                group = []
            group.append((time, element))
        if group:
            events.setdefault(group[-1][0], []).extend(e for _, e in group)
        release_at = self.schedule.release_s
        if not state.released and release_at is not None:
            require(release_at >= left, "Missed a scheduled fixture release")
            if release_at <= right:
                events.setdefault(release_at, [])
        snapshots = []
        for time, forming in sorted(events.items()):
            fraction = float((time-left)/(right-left))
            # Use the exact accepted samples at both bounds.
            T = frame.seed_K if time == left else frame.temperature_K if time == right else (
                frame.seed_K + fraction*(frame.temperature_K-frame.seed_K))
            alpha = start if time == left else end if time == right else start+fraction*(end-start)
            if (len(newborn) and time == left) or forming or (time == release_at and not state.released):
                pre = self.response(state, frame.step, time, "PRE_EVENT", T, alpha)
                available = self._nodes(pre.mechanical_active)
                for e in (newborn if time == left else ()):
                    a["born_step"][e] = frame.born_step[e]
                    a["birth_time_s"][e] = str(left)
                    a["birth_temperature_K"][e] = pre.temperature_at_points_K[e]
                    a["birth_alpha"][e] = frame.alpha_at_birth[e]
                    a["birth_u_m"][e] = pre.displacement_m[self.mesh.connectivity[e]]
                    a["birth_observed_nodes"][e] = available[self.mesh.connectivity[e]]
                for e in forming:
                    card = self.cards[e]
                    initial_card = frame.born_step[e] == 0 and time == 0 and card.initial_reference == "CARD"
                    a["formation_time_s"][e] = str(time)
                    a["reference_temperature_K"][e] = card.reference_K if initial_card else pre.temperature_at_points_K[e]
                    a["reference_alpha"][e] = card.reference_alpha if initial_card else alpha[e]
                    a["reference_u_m"][e] = 0. if initial_card else pre.displacement_m[self.mesh.connectivity[e]]
                    a["reference_observed_nodes"][e] = available[self.mesh.connectivity[e]] & (not initial_card)
                    a["mechanical_active"][e] = True
                if forming:
                    snapshots.append(pre)
                if time == release_at and not state.released:
                    if self.schedule.release_max_K is not None:
                        require(T[self._nodes(frame.active)].max() <= self.schedule.release_max_K, "Release temperature guard")
                    if self.schedule.release_max_delta_alpha is not None:
                        require(np.nanmax(np.where(frame.active[:,None], end-start, np.nan), initial=0.)
                                <= self.schedule.release_max_delta_alpha, "Release reaction guard")
                    snapshots.append(self.response(state, frame.step, time, "BEFORE_RELEASE", T, alpha))
                    state.released = True
                    snapshots.append(self.response(state, frame.step, time, "AFTER_RELEASE", T, alpha))
            if time == right:
                endpoint = self.response(state, frame.step, time, "PHYSICAL_ENDPOINT", T, alpha)
        state.step, state.time_s, state.upstream_sha256 = frame.step, right, frame.joint_sha256
        for name, data in {
                "temperature_K": frame.temperature_K, "alpha": frame.alpha, "alpha_rate_s_inv": frame.alpha_rate_s_inv,
                "displacement_m": endpoint.displacement_m, "reaction_N": endpoint.reaction_N,
                "kinematic": endpoint.kinematic_strain, "reference": endpoint.reference_strain,
                "total": endpoint.total_strain, "thermal": endpoint.thermal_strain, "chemical": endpoint.chemical_strain,
                "elastic": endpoint.elastic_strain, "stress_Pa": endpoint.stress_Pa}.items():
            a[name] = data.copy()
        if event_sink is not None:
            event_sink(snapshots)
        self.state = state
        return endpoint
