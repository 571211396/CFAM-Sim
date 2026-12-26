"""Controlled fixed-point thermochemical update for one thermal increment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .kinetics import CureKineticsModel, assert_cure_bounds, rk4_cure_increment
from .reaction_heat import ReactionHeatModel


@dataclass(frozen=True)
class CouplingTolerances:
    temperature_K: float
    alpha: float
    maximum_iterations: int
    minimum_iterations: int = 2
    relaxation: float = 1.0

    def validate(self) -> None:
        if min(self.temperature_K, self.alpha) <= 0.0:
            raise ValueError("coupling tolerances must be positive")
        if self.maximum_iterations < self.minimum_iterations < 1:
            raise ValueError("invalid coupling iteration limits")
        if not 0.0 < self.relaxation <= 1.0:
            raise ValueError("relaxation must lie in (0,1]")


@dataclass(frozen=True)
class ThermochemicalStepResult:
    alpha: np.ndarray
    cure_rate_s: np.ndarray
    heat_generation_W_m3: np.ndarray
    temperature_K: np.ndarray
    iterations: int
    temperature_correction_K: float
    alpha_correction: float
    converged: bool


ThermalIncrementBackend = Callable[[np.ndarray, int], np.ndarray]


def solve_coupled_increment(
    kinetics: CureKineticsModel,
    reaction_heat: ReactionHeatModel,
    alpha_previous,
    temperature_previous_K,
    timestep_s: float,
    density_composite_kg_m3: float,
    backend: ThermalIncrementBackend,
    tolerances: CouplingTolerances,
    *,
    maximum_kinetics_internal_step_s: float,
    exotherm_enabled: bool = True,
) -> ThermochemicalStepResult:
    """Picard-couple cure and a thermal backend from the same previous state."""
    tolerances.validate()
    alpha_0 = np.asarray(alpha_previous, dtype=float)
    temperature_0 = np.asarray(temperature_previous_K, dtype=float)
    if alpha_0.shape != temperature_0.shape:
        raise ValueError("element cure and temperature fields must align")
    assert_cure_bounds(alpha_0)
    if not exotherm_enabled:
        # A post-processing-only cure update is one-way, not a fixed-point
        # problem: solve the thermal increment once with no reaction source,
        # then integrate alpha over that accepted temperature increment.
        solved_temperature = np.asarray(backend(np.zeros_like(alpha_0), 1), dtype=float)
        if solved_temperature.shape != temperature_0.shape:
            raise ValueError("thermal backend returned an incompatible field")
        alpha = rk4_cure_increment(
            kinetics, alpha_0, temperature_0, solved_temperature, timestep_s,
            maximum_internal_step_s=maximum_kinetics_internal_step_s,
        )
        assert_cure_bounds(alpha)
        cure_rate = (alpha - alpha_0) / timestep_s
        return ThermochemicalStepResult(
            alpha=alpha,
            cure_rate_s=cure_rate,
            heat_generation_W_m3=np.zeros_like(alpha),
            temperature_K=solved_temperature,
            iterations=1,
            temperature_correction_K=0.0,
            alpha_correction=0.0,
            converged=True,
        )
    trial_temperature = temperature_0.copy()
    previous_iteration_alpha = alpha_0.copy()
    last_temperature_correction = float("inf")
    last_alpha_correction = float("inf")
    for iteration in range(1, tolerances.maximum_iterations + 1):
        alpha = rk4_cure_increment(
            kinetics, alpha_0, temperature_0, trial_temperature, timestep_s,
            maximum_internal_step_s=maximum_kinetics_internal_step_s,
        )
        cure_rate = (alpha - alpha_0) / timestep_s
        heat = reaction_heat.volumetric_heat_generation_W_m3(
            density_composite_kg_m3, cure_rate
        )
        if not exotherm_enabled:
            heat = np.zeros_like(heat)
        solved_temperature = np.asarray(backend(heat, iteration), dtype=float)
        if solved_temperature.shape != temperature_0.shape:
            raise ValueError("thermal backend returned an incompatible field")
        last_temperature_correction = float(np.max(np.abs(solved_temperature - trial_temperature)))
        last_alpha_correction = float(np.max(np.abs(alpha - previous_iteration_alpha)))
        converged = (
            iteration >= tolerances.minimum_iterations
            and last_temperature_correction <= tolerances.temperature_K
            and last_alpha_correction <= tolerances.alpha
        )
        if converged:
            assert_cure_bounds(alpha)
            return ThermochemicalStepResult(
                alpha=alpha, cure_rate_s=cure_rate, heat_generation_W_m3=heat,
                temperature_K=solved_temperature, iterations=iteration,
                temperature_correction_K=last_temperature_correction,
                alpha_correction=last_alpha_correction, converged=True,
            )
        trial_temperature = (
            tolerances.relaxation * solved_temperature
            + (1.0 - tolerances.relaxation) * trial_temperature
        )
        previous_iteration_alpha = alpha
    raise RuntimeError(
        "THERMOCHEMICAL_COUPLING_NOT_CONVERGED: "
        f"dT={last_temperature_correction}, dalpha={last_alpha_correction}"
    )
