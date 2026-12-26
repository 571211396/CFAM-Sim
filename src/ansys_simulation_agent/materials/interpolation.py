"""Auditable linear interpolation and thermal-energy integration."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .schema import MaterialDefinition, TabulatedProperty


def evaluate_property(
    prop: TabulatedProperty, temperatures_K: ArrayLike
) -> NDArray[np.float64] | float:
    values = np.asarray(temperatures_K, dtype=float)
    if np.any(values < prop.valid_min_K) or np.any(values > prop.valid_max_K):
        raise ValueError(
            f"{prop.name}: requested temperature outside [{prop.valid_min_K}, {prop.valid_max_K}] K"
        )
    if prop.is_constant:
        result = np.full(values.shape, prop.values_SI[0], dtype=float)
    else:
        table_min, table_max = prop.temperatures_K[0], prop.temperatures_K[-1]
        if np.any(values < table_min) or np.any(values > table_max):
            raise ValueError(
                f"{prop.name}: interpolation requested outside tabulated points; "
                "extend the table explicitly"
            )
        result = np.interp(values, prop.temperatures_K, prop.values_SI)
    return float(result) if result.ndim == 0 else result


def _integration_grid(material: MaterialDefinition, lower: float, upper: float) -> np.ndarray:
    internal = {
        point
        for prop in (material.rho, material.cp)
        for point in prop.temperatures_K
        if lower < point < upper
    }
    return np.asarray([lower, *sorted(internal), upper], dtype=float)


def volumetric_enthalpy_change_J_m3(
    material: MaterialDefinition,
    temperatures_K: ArrayLike,
    reference_temperature_K: float,
) -> NDArray[np.float64] | float:
    """Integrate rho(T)*Cp(T) dT piecewise; no extrapolation is allowed."""
    requested = np.asarray(temperatures_K, dtype=float)
    flattened = requested.reshape(-1)
    output = np.empty_like(flattened)
    for index, temperature in enumerate(flattened):
        sign = 1.0 if temperature >= reference_temperature_K else -1.0
        lower, upper = sorted((float(temperature), reference_temperature_K))
        grid = _integration_grid(material, lower, upper)
        rho = np.asarray(evaluate_property(material.rho, grid), dtype=float)
        cp = np.asarray(evaluate_property(material.cp, grid), dtype=float)
        # rho and Cp are linear on each interval; their product is quadratic.
        integral = 0.0
        for left in range(grid.size - 1):
            width = grid[left + 1] - grid[left]
            rho0, rho1 = rho[left], rho[left + 1]
            cp0, cp1 = cp[left], cp[left + 1]
            drho, dcp = rho1 - rho0, cp1 - cp0
            integral += width * (
                rho0 * cp0 + 0.5 * (rho0 * dcp + cp0 * drho) + drho * dcp / 3.0
            )
        output[index] = sign * integral
    shaped = output.reshape(requested.shape)
    return float(shaped) if shaped.ndim == 0 else shaped
