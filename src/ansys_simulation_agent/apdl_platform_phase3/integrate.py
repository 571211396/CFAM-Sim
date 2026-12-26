"""Error-controlled local cure integration on the given thermal interpolation."""

from dataclasses import dataclass
import math

import numpy as np

from ansys_simulation_agent.cure.kinetics import NthOrderKinetics, rk4_cure_increment

from .history import require
from .material import number


GAUSS = {}
for order in (3, 5):
    positions, weights = np.polynomial.legendre.leggauss(order)
    GAUSS[order] = (0.5 * (1 + positions), 0.5 * weights)


@dataclass(frozen=True)
class Controls:
    max_substep_s: float = 0.02
    abs_alpha: float = 1e-10
    rel_alpha: float = 1e-8
    max_refinements: int = 12

    def __post_init__(self):
        number(self.max_substep_s, "maximum internal step", positive=True)
        number(self.abs_alpha, "absolute integration tolerance", maximum=1, positive=True)
        number(self.rel_alpha, "relative integration tolerance", maximum=1, positive=True)
        require(type(self.max_refinements) is int and 0 <= self.max_refinements <= 20,
                "Invalid upper bound on local integration refinements")


def hazard(term, start, end, dt, count, order):
    result = np.zeros_like(start)
    difference = (end - start) / count
    positions, weights = GAUSS[order]
    # Evaluate Arrhenius on the declared linear interpolation, not at the native endpoint alone.
    for segment in range(count):
        for point, weight in zip(positions, weights, strict=True):
            result += weight * term.value(start + (segment + point) * difference)
    return (dt / count) * result


def advance_nth(alpha, cumulative_rate, exponent):
    if exponent == 1.0:
        return alpha - (1 - alpha) * np.expm1(-cumulative_rate)
    unreacted = 1 - alpha
    result = np.ones_like(alpha)
    reactive = unreacted > 0
    inverse_power = 1 - exponent
    log_r = np.log(unreacted[reactive])
    with np.errstate(over="ignore"):
        scaled_rate = -inverse_power * cumulative_rate[reactive] * np.exp(-inverse_power * log_r)
    # For n < 1 the exact solution can reach its zero-unreacted equilibrium in finite time.
    evolving = scaled_rate > -1
    updated = np.ones_like(scaled_rate)
    updated[evolving] = (alpha[reactive][evolving] - unreacted[reactive][evolving]
                         * np.expm1(np.log1p(scaled_rate[evolving]) / inverse_power))
    result[reactive] = updated
    return result


def valid_state(values, previous, bounds):
    return (np.isfinite(values).all() and np.all(values >= previous)
            and np.all(values >= bounds[0]) and np.all(values <= bounds[1]))


def advance(law, alpha, temperature_start_K, temperature_end_K, dt_s, controls):
    alpha, start, end = (np.asarray(x, dtype=np.float64)
                         for x in (alpha, temperature_start_K, temperature_end_K))
    dt = number(dt_s, "physical integration interval", positive=True)
    require(alpha.shape == start.shape == end.shape and alpha.size > 0,
            "Temperature and cure state shapes must match and be nonempty")
    require(valid_state(alpha, alpha, law.alpha_range), "Initial cure outside the law applicability range")
    low, high = law.temperature_range_K
    require(np.isfinite(start).all() and np.isfinite(end).all()
            and min(start.min(), end.min()) >= low and max(start.max(), end.max()) <= high,
            f"Temperature outside {law.name} range [{low:g}, {high:g}] K")
    count = max(1, math.ceil(dt / controls.max_substep_s))
    model = law.model
    for _ in range(1 + controls.max_refinements):
        if isinstance(model, NthOrderKinetics):
            coarse, fine = (advance_nth(alpha, hazard(model.arrhenius, start, end, dt, count, order),
                                        model.reaction_order) for order in (3, 5))
            error = np.abs(fine - coarse)
            fine_step = dt / count
        else:
            try:
                coarse, fine = (rk4_cure_increment(model, alpha, start, end, dt,
                                                   maximum_internal_step_s=dt / subdivisions)
                                for subdivisions in (count, 2 * count))
            except ValueError as exc:
                if not str(exc).startswith(("CURE_STATE_OVERSHOOT", "CURE_STATE_NONMONOTONIC")):
                    raise
                count *= 2
                continue
            error = np.abs(fine - coarse) / 15
            fine_step = dt / (2 * count)
        if np.all(error <= controls.abs_alpha + controls.rel_alpha * np.abs(fine)):
            require(valid_state(fine, alpha, law.alpha_range),
                    f"Cure solution outside the model range or nonmonotonic: {law.name}")
            return fine, float(error.max()), fine_step
        count *= 2
    raise ValueError(f"Cure integration tolerance was not reached for {law.name}")
