"""Trial, science acceptance and joint state for thermal–cure coupling."""

from dataclasses import asdict, dataclass
from fractions import Fraction
import math
from pathlib import Path
import tomllib

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file
from ansys_simulation_agent.apdl_platform_phase3.integrate import Controls, advance
from ansys_simulation_agent.apdl_platform_phase3.material import number


SCHEMES = {"oneway", "explicit", "predictor_corrector", "implicit"}


def sealed_array(value):
    copy = np.array(value, copy=True)
    copy.setflags(write=False)
    return copy


@dataclass(frozen=True)
class Policy:
    scheme: str
    max_trials: int = 8
    temperature_abs_K: float = 1e-4
    cure_abs: float = 1e-8
    heat_abs_J: float = 1e-12
    heat_rel: float = 1e-6
    balance_abs_J: float = 1e-12
    balance_rel: float = .03
    relaxation: float = 1.
    load_readback_relative: float = 1e-9
    load_readback_abs_W_m3: float = 1e-12
    permit_missing_heat_for_zero_benchmark: bool = False

    def __post_init__(self):
        require(self.scheme in SCHEMES, "Unknown coupling scheme")
        require(type(self.max_trials) is int and 1 <= self.max_trials <= 64
                and (self.scheme not in {"predictor_corrector", "implicit"} or self.max_trials >= 2),
                "Invalid limit on within-step thermal trials")
        for key in ("temperature_abs_K", "cure_abs", "heat_abs_J", "balance_abs_J", "load_readback_abs_W_m3"):
            number(getattr(self, key), key, positive=True)
        for key in ("heat_rel", "balance_rel", "relaxation", "load_readback_relative"):
            number(getattr(self, key), key, positive=True, maximum=1)
        require(type(self.permit_missing_heat_for_zero_benchmark) is bool, "Zero-enthalpy flag must be boolean")

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as f:
            doc = tomllib.load(f)
        require(set(doc) <= {"coupling", "integration", "mapping"}, "Unknown coupling configuration fields")
        return cls(**doc["coupling"]), Controls(**doc.get("integration", {})), doc.get("mapping", "centroid")


@dataclass(frozen=True)
class Ledger:
    laser_J: float = 0.
    reaction_J: float = 0.  # native applied HGEN, or mock backend counterpart
    chemical_J: float = 0.  # actual accepted change in progress; diagnostic for one-way
    birth_J: float = 0.
    convection_J: float = 0.  # signed, positive for loss
    storage_J: float = 0.  # cumulative change from the initial committed state

    @property
    def residual_J(self):
        return math.fsum((self.storage_J, -self.birth_J, -self.laser_J, -self.reaction_J, self.convection_J))

    def __add__(self, increment):
        return Ledger(*(math.fsum((getattr(self, key), value)) for key, value in asdict(increment).items()))


@dataclass(frozen=True)
class JointState:
    step: int
    time_s: Fraction
    temperature_K: np.ndarray
    active: np.ndarray
    born_step: np.ndarray
    alpha: np.ndarray
    alpha_at_birth: np.ndarray
    alpha_rate_s_inv: np.ndarray
    chemical_J_by_element: np.ndarray
    ledger: Ledger
    parent_identity: str

    def __post_init__(self):
        for name in ("temperature_K", "active", "born_step", "alpha", "alpha_at_birth",
                     "alpha_rate_s_inv", "chemical_J_by_element"):
            object.__setattr__(self, name, sealed_array(getattr(self, name)))


@dataclass(frozen=True)
class Step:
    parent: JointState
    right_s: Fraction
    seed_K: np.ndarray
    active: np.ndarray
    born: np.ndarray
    alpha_left: np.ndarray

    @property
    def index(self):
        return self.parent.step + 1

    @property
    def dt_s(self):
        return float(self.right_s - self.parent.time_s)


@dataclass(frozen=True)
class Chemistry:
    endpoint_alpha: np.ndarray
    energy_J_by_point: np.ndarray
    hgen_W_m3: np.ndarray
    alpha_rate_s_inv: np.ndarray
    local_alpha_error: float


@dataclass(frozen=True)
class ThermalTrial:
    step: int
    right_s: Fraction
    temperature_K: np.ndarray
    actual_hgen_W_m3: np.ndarray
    actual_volume_m3: np.ndarray
    laser_J: float
    birth_J: float
    convection_J: float
    storage_increment_J: float
    source: str


@dataclass(frozen=True)
class Acceptance:
    state: JointState
    diagnostics: tuple[dict, ...]
    mapped_hgen_W_m3: np.ndarray
    alpha_left: np.ndarray
    reaction_energy_J_by_point: np.ndarray
    energy_increment: Ledger
    source: str


class Coupler:
    """The caller publishes an Acceptance once. Trials never mutate a committed state."""

    def __init__(self, projection, card, policy, controls=Controls()):
        self.points, self.card, self.policy, self.controls = projection, card, policy, controls
        m = projection.mesh
        require(np.array_equal(projection.elements, np.arange(len(m.element_ids))),
                "Feedback requires a full thermal volume mesh")
        self.volume_m3 = m.volume_m3
        self.reactive = np.zeros(len(m.element_ids), dtype=bool)
        self.groups = []
        keys = set(zip(m.material_ids.tolist(), m.regions.tolist(), strict=True))
        for mat, region in sorted(keys):
            require((mat, region) in card.regions, f"Missing coupling material region {(mat, region)}")
            binding = card.regions[mat, region]
            mask = (m.material_ids == mat) & (m.regions == region)
            if binding.law is not None:
                require(policy.scheme == "oneway" or binding.heat is not None or
                        (policy.permit_missing_heat_for_zero_benchmark and card.classification == "SYNTHETIC_BENCHMARK"),
                        f"Reaction enthalpy and mass basis are required for feedback in {region}")
                self.groups.append((mask, binding))
                self.reactive |= mask
        self.alpha_shape = projection.xyz_m.shape[:2]

    def initial(self, temperature_K, identity):
        self.points.temperatures(np.asarray(temperature_K))
        active = self.points.first_active_step == 0
        alpha = np.full(self.alpha_shape, np.nan)
        for mask, binding in self.groups:
            alpha[mask & active] = binding.initial_alpha
        return JointState(0, Fraction(0), temperature_K, active, np.where(active, 0, -1),
                          alpha, alpha, np.full_like(alpha, np.nan), np.zeros(len(active)), Ledger(), identity)

    def prepare(self, parent, right_s, seed_K, active):
        require(isinstance(right_s, Fraction) and right_s > parent.time_s, "Physical time must advance exactly")
        active = np.asarray(active)
        require(active.dtype == bool and np.array_equal(active, self.points.first_active_step <= parent.step + 1)
                and np.array_equal(parent.active, self.points.first_active_step <= parent.step),
                "Material activation differs from the signed schedule")
        seed_K = np.asarray(seed_K)
        self.points.temperatures(seed_K)
        existing = np.unique(self.points.conn[parent.active])
        require(np.array_equal(seed_K[existing], parent.temperature_K[existing]),
                "The step seed must preserve committed temperatures at shared/old nodes")
        born = active & ~parent.active
        alpha_left = parent.alpha.copy()
        for mask, binding in self.groups:
            alpha_left[born & mask] = binding.initial_alpha
        return Step(parent, right_s, sealed_array(seed_K), sealed_array(active), sealed_array(born),
                    sealed_array(alpha_left))

    def chemistry(self, step, estimate_K):
        left = self.points.temperatures(step.seed_K)
        end = self.points.temperatures(np.asarray(estimate_K))
        updated = step.alpha_left.copy()
        rate = np.full(self.alpha_shape, np.nan)
        joules = np.zeros(self.alpha_shape)
        error = 0.
        for group, binding in self.groups:
            mask = group & step.active
            if not mask.any():
                continue
            start_a = step.alpha_left[mask]
            result, err, _ = advance(binding.law, start_a, left[mask], end[mask], step.dt_s, self.controls)
            updated[mask] = result
            rate[mask] = binding.law.model.rate(end[mask], result)
            if binding.heat:
                # The Phase 3 mass-basis model normalizes exactly once. Here its
                # argument is Δalpha, so this returns energy density, not power.
                energy_density = binding.heat.volumetric_heat_generation_W_m3(binding.density_kg_m3,
                                                                               result - start_a)
                joules[mask] = energy_density * self.points.volume_m3[mask]
            error = max(error, err)
        hgen = np.sum(joules, axis=1) / (self.volume_m3 * step.dt_s)
        require(np.isfinite(joules).all() and (joules >= 0).all() and np.isfinite(hgen).all()
                and np.isfinite(rate[step.active & self.reactive]).all()
                and not hgen[~(step.active & self.reactive)].any(), "Invalid material reaction mapping")
        return Chemistry(sealed_array(updated), sealed_array(joules), sealed_array(hgen), sealed_array(rate), error)

    def verify_thermal(self, step, trial, intended_load):
        self.points.temperatures(np.asarray(trial.temperature_K))
        require(trial.step == step.index and trial.right_s == step.right_s
                and isinstance(trial.source, str) and trial.source, "Thermal trial clock or source differs")
        actual = np.asarray(trial.actual_hgen_W_m3)
        volume = np.asarray(trial.actual_volume_m3)
        require(actual.shape == intended_load.shape == volume.shape == step.active.shape
                and np.isfinite(actual).all() and (actual >= 0).all()
                and np.allclose(volume, self.volume_m3, rtol=1e-9, atol=0.)
                and not actual[~(step.active & self.reactive)].any()
                and np.allclose(actual, intended_load, rtol=self.policy.load_readback_relative,
                                atol=self.policy.load_readback_abs_W_m3), "Applied HGEN or native ELEM volume disagrees")
        return float(np.dot(actual, volume) * step.dt_s)

    def heat_balance(self, step, trial, applied, chemical):
        increment = Ledger(trial.laser_J, applied, chemical, trial.birth_J, trial.convection_J,
                           trial.storage_increment_J)
        require(all(math.isfinite(v) for v in asdict(increment).values())
                and increment.laser_J >= 0, "Nonphysical thermal ledger")
        total = step.parent.ledger + increment
        for ledger in (increment, total):
            # Energy scale is positive input plus sensible birth where applicable.
            scale = math.fsum((ledger.laser_J, ledger.reaction_J, abs(ledger.birth_J)))
            require(abs(ledger.residual_J) <= self.policy.balance_abs_J + self.policy.balance_rel * scale,
                    f"Thermochemical energy residual exceeds bound ({ledger.residual_J:.8g} J)")
        return increment, total

    def finish(self, step, trial, chemical, intended_load, diagnostics=()):
        actual = self.verify_thermal(step, trial, intended_load)
        expected = float(chemical.energy_J_by_point.sum())
        target = 0. if self.policy.scheme == "oneway" else expected
        require(abs(actual - target) <= self.policy.heat_abs_J + self.policy.load_readback_relative * target,
                "Volume-integrated applied reaction energy is inconsistent with the cure ledger")
        increment, total = self.heat_balance(step, trial, actual, expected)
        rates = chemical.alpha_rate_s_inv.copy()
        temperatures = self.points.temperatures(np.asarray(trial.temperature_K))
        for group, binding in self.groups:
            mask = group & step.active
            if mask.any():
                domain = temperatures[mask]
                lo, hi = binding.law.temperature_range_K
                require(domain.min() >= lo and domain.max() <= hi, "Accepted temperatures outside cure fit range")
                rates[mask] = binding.law.model.rate(domain, chemical.endpoint_alpha[mask])
                require(np.isfinite(rates[mask]).all(), "Non-finite endpoint cure rate")
        born_step = np.where(step.born, step.index, step.parent.born_step)
        anchor = step.parent.alpha_at_birth.copy()
        anchor[step.born] = step.alpha_left[step.born]
        candidate = JointState(step.index, step.right_s, trial.temperature_K, step.active, born_step,
                               chemical.endpoint_alpha, anchor, rates,
                               step.parent.chemical_J_by_element + chemical.energy_J_by_point.sum(axis=1),
                               total, step.parent.parent_identity)
        return Acceptance(candidate, tuple(diagnostics), sealed_array(intended_load), step.alpha_left,
                          chemical.energy_J_by_point, increment, trial.source)

    def advance(self, step, backend):
        """Call backend(Step, uniform_SOLID278_HGEN, trial_number) with unchanged initial conditions."""
        mode = self.policy.scheme
        if mode == "oneway":
            hgen = sealed_array(np.zeros(len(step.active)))
            native = backend(step, hgen, 1)
            chemical = self.chemistry(step, native.temperature_K)
            return self.finish(step, native, chemical, hgen, ({"trial": 1, "mode": mode},))
        guess = step.seed_K
        diagnostics = []
        count = {"explicit": 1, "predictor_corrector": 2}.get(mode, self.policy.max_trials)
        mask = step.active & self.reactive
        nodes = np.unique(self.points.conn[step.active])
        for i in range(1, count+1):
            chemical = self.chemistry(step, guess)
            native = backend(step, chemical.hgen_W_m3, i)
            actual = self.verify_thermal(step, native, chemical.hgen_W_m3)
            checked = self.chemistry(step, native.temperature_K)
            dT = float(np.max(np.abs(native.temperature_K[nodes]-guess[nodes]), initial=0))
            da = float(np.max(np.abs(checked.endpoint_alpha[mask]-chemical.endpoint_alpha[mask]), initial=0))
            dQ = float(np.abs(checked.energy_J_by_point - chemical.energy_J_by_point).sum())
            q = float(chemical.energy_J_by_point.sum())
            step_ledger, total_ledger = self.heat_balance(step, native, actual, q)
            close = dT <= self.policy.temperature_abs_K and da <= self.policy.cure_abs and \
                dQ <= self.policy.heat_abs_J + self.policy.heat_rel * q
            diagnostics.append({"trial": i, "mode": mode, "temperature_delta_K": dT, "alpha_delta": da,
                                "reaction_energy_delta_L1_J": dQ, "reaction_energy_J": q,
                                "step_balance_residual_J": step_ledger.residual_J,
                                "cumulative_balance_residual_J": total_ledger.residual_J,
                                "converged": close})
            if mode == "explicit" or (i >= 2 and close):
                return self.finish(step, native, chemical, chemical.hgen_W_m3, diagnostics)
            # Predictor–corrector uses the full first correction, implicit may damp its fixed-point update.
            factor = 1. if mode == "predictor_corrector" else self.policy.relaxation
            guess = sealed_array(guess + factor * (native.temperature_K - guess))
        raise CouplingNotConverged(diagnostics)


class CouplingNotConverged(RuntimeError):
    def __init__(self, diagnostics):
        super().__init__(f"Coupling did not converge in {len(diagnostics)} trials; step not committed")
        self.diagnostics = tuple(diagnostics)
