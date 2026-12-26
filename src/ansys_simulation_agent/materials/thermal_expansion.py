"""Thermal expansion formulae kept separate from MAPDL command generation."""

from __future__ import annotations


def alpx_secant_strain(coefficient_per_K: float, temperature_K: float, reference_K: float) -> float:
    """Return secant thermal strain for a constant ALPX definition."""
    return coefficient_per_K * (temperature_K - reference_K)


def free_expansion(coefficient_per_K: float, delta_temperature_K: float, length_m: float) -> float:
    return coefficient_per_K * delta_temperature_K * length_m


def restrained_thermal_stress(
    youngs_modulus_Pa: float, coefficient_per_K: float, delta_temperature_K: float
) -> float:
    return -youngs_modulus_Pa * coefficient_per_K * delta_temperature_K
