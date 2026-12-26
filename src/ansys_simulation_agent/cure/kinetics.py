"""Solver-independent synthetic thermoset cure-kinetics models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


GAS_CONSTANT_J_MOLK = 8.31446261815324


def _array(value) -> np.ndarray:
    return np.asarray(value, dtype=float)


def assert_cure_bounds(alpha, *, tolerance: float = 1.0e-12) -> None:
    values = _array(alpha)
    if not np.all(np.isfinite(values)):
        raise ValueError("CURE_STATE_NONFINITE")
    if np.any(values < -tolerance) or np.any(values > 1.0 + tolerance):
        raise ValueError(
            f"CURE_STATE_OVERSHOOT: [{float(values.min())}, {float(values.max())}]"
        )


class CureKineticsModel(ABC):
    """History-rate interface shared by all cure models."""

    @abstractmethod
    def rate(self, temperature_K, alpha):
        """Return d(alpha)/dt for temperature and current degree of cure."""


@dataclass(frozen=True)
class ArrheniusTerm:
    pre_exponential_factor_s: float
    activation_energy_J_mol: float
    gas_constant_J_molK: float = GAS_CONSTANT_J_MOLK

    def validate(self) -> None:
        if self.pre_exponential_factor_s <= 0.0 or self.activation_energy_J_mol < 0.0:
            raise ValueError("invalid Arrhenius parameters")
        if self.gas_constant_J_molK <= 0.0:
            raise ValueError("gas constant must be positive")

    def value(self, temperature_K):
        self.validate()
        temperature = _array(temperature_K)
        if np.any(temperature <= 0.0) or not np.all(np.isfinite(temperature)):
            raise ValueError("temperature must be finite and positive")
        return self.pre_exponential_factor_s * np.exp(
            -self.activation_energy_J_mol / (self.gas_constant_J_molK * temperature)
        )


@dataclass(frozen=True)
class NthOrderKinetics(CureKineticsModel):
    arrhenius: ArrheniusTerm
    reaction_order: float = 1.0
    model_status: str = "BENCHMARK"

    def rate(self, temperature_K, alpha):
        values = _array(alpha)
        assert_cure_bounds(values)
        if self.reaction_order <= 0.0 or self.model_status != "BENCHMARK":
            raise ValueError("invalid benchmark nth-order model")
        return self.arrhenius.value(temperature_K) * np.maximum(1.0 - values, 0.0) ** self.reaction_order


@dataclass(frozen=True)
class AutocatalyticKinetics(CureKineticsModel):
    noncatalytic: ArrheniusTerm
    autocatalytic: ArrheniusTerm
    autocatalytic_order: float
    reaction_order: float
    model_status: str = "BENCHMARK"

    def rate(self, temperature_K, alpha):
        values = _array(alpha)
        assert_cure_bounds(values)
        if min(self.autocatalytic_order, self.reaction_order) <= 0.0:
            raise ValueError("autocatalytic orders must be positive")
        if self.model_status != "BENCHMARK":
            raise ValueError("Phase 4D model is benchmark-only")
        return (
            self.noncatalytic.value(temperature_K)
            + self.autocatalytic.value(temperature_K) * np.maximum(values, 0.0) ** self.autocatalytic_order
        ) * np.maximum(1.0 - values, 0.0) ** self.reaction_order


@dataclass(frozen=True)
class CureState:
    alpha_initial: float
    alpha_current: float
    cure_rate_s: float
    temperature_K: float
    time_s: float

    def validate(self) -> None:
        assert_cure_bounds((self.alpha_initial, self.alpha_current))
        if self.cure_rate_s < -1.0e-14 or self.temperature_K <= 0.0 or self.time_s < 0.0:
            raise ValueError("invalid cure state")


def rk4_cure_increment(
    model: CureKineticsModel,
    alpha_previous,
    temperature_start_K,
    temperature_end_K,
    timestep_s: float,
    *,
    maximum_internal_step_s: float,
):
    """Advance cure with RK4 and linear temperature interpolation over one increment."""
    if timestep_s <= 0.0 or maximum_internal_step_s <= 0.0:
        raise ValueError("positive time increments are required")
    alpha = _array(alpha_previous).copy()
    assert_cure_bounds(alpha)
    start = np.broadcast_to(_array(temperature_start_K), alpha.shape)
    end = np.broadcast_to(_array(temperature_end_K), alpha.shape)
    count = max(1, int(np.ceil(timestep_s / maximum_internal_step_s)))
    step = timestep_s / count
    for index in range(count):
        fraction = index / count
        temperature_0 = start + (end - start) * fraction
        temperature_mid = start + (end - start) * (fraction + 0.5 / count)
        temperature_1 = start + (end - start) * (fraction + 1.0 / count)
        k1 = _array(model.rate(temperature_0, alpha))
        k2 = _array(model.rate(temperature_mid, alpha + 0.5 * step * k1))
        k3 = _array(model.rate(temperature_mid, alpha + 0.5 * step * k2))
        k4 = _array(model.rate(temperature_1, alpha + step * k3))
        candidate = alpha + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        assert_cure_bounds(candidate)
        if np.any(candidate + 1.0e-14 < alpha):
            raise ValueError("CURE_STATE_NONMONOTONIC")
        alpha = candidate
    return alpha


def integrate_cure_history(
    model: CureKineticsModel,
    times_s,
    temperatures_K,
    alpha_initial: float,
    *,
    maximum_internal_step_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    times = _array(times_s)
    temperatures = _array(temperatures_K)
    if times.ndim != 1 or temperatures.shape != times.shape or times.size < 2:
        raise ValueError("aligned one-dimensional time and temperature histories are required")
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("times must be strictly increasing")
    alpha = np.empty_like(times)
    rates = np.empty_like(times)
    alpha[0] = alpha_initial
    rates[0] = float(model.rate(temperatures[0], alpha_initial))
    for index in range(1, times.size):
        alpha[index] = float(rk4_cure_increment(
            model, alpha[index - 1], temperatures[index - 1], temperatures[index],
            float(times[index] - times[index - 1]),
            maximum_internal_step_s=maximum_internal_step_s,
        ))
        rates[index] = float(model.rate(temperatures[index], alpha[index]))
    assert_cure_bounds(alpha)
    return alpha, rates


def first_order_analytical_alpha(alpha_initial: float, rate_constant_s: float, time_s):
    if rate_constant_s < 0.0:
        raise ValueError("rate constant cannot be negative")
    assert_cure_bounds(alpha_initial)
    return 1.0 - (1.0 - alpha_initial) * np.exp(-rate_constant_s * _array(time_s))
