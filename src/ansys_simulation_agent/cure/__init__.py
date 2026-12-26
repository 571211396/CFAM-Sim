"""Cure kinetics and thermochemical coupling public API."""

from .coupling import CouplingTolerances, ThermochemicalStepResult, solve_coupled_increment
from .kinetics import (
    GAS_CONSTANT_J_MOLK,
    ArrheniusTerm,
    AutocatalyticKinetics,
    CureKineticsModel,
    CureState,
    NthOrderKinetics,
    assert_cure_bounds,
    first_order_analytical_alpha,
    integrate_cure_history,
    rk4_cure_increment,
)
from .reaction_heat import ReactionHeatBasis, ReactionHeatModel

__all__ = [
    "GAS_CONSTANT_J_MOLK", "ArrheniusTerm", "AutocatalyticKinetics",
    "CouplingTolerances", "CureKineticsModel", "CureState", "NthOrderKinetics",
    "ReactionHeatBasis", "ReactionHeatModel", "ThermochemicalStepResult",
    "assert_cure_bounds", "first_order_analytical_alpha", "integrate_cure_history",
    "rk4_cure_increment", "solve_coupled_increment",
]
