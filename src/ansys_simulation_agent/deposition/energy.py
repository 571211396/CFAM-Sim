"""Changing-active-mass energy accounting for thermal deposition."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def element_volumes_m3(mesh) -> np.ndarray:
    values = []
    coordinates = mesh.node_coordinates_m
    for connectivity in mesh.solid_connectivity:
        points = coordinates[np.asarray(connectivity, dtype=int) - 1]
        values.append(float(np.prod(points.max(axis=0) - points.min(axis=0))))
    return np.asarray(values)


def active_nodal_volume_weights_m3(mesh, active_element_ids) -> np.ndarray:
    weights = np.zeros(mesh.node_count, dtype=float)
    volumes = element_volumes_m3(mesh)
    for element_id in active_element_ids:
        connectivity = np.asarray(mesh.solid_connectivity[int(element_id) - 1], dtype=int) - 1
        weights[connectivity] += volumes[int(element_id) - 1] / 8.0
    return weights


def specific_sensible_enthalpy_J_kg(temperature_K, reference_temperature_K: float,
                                    specific_heat_J_kgK) -> np.ndarray:
    temperature = np.asarray(temperature_K, dtype=float)
    if np.isscalar(specific_heat_J_kgK):
        cp = float(specific_heat_J_kgK)
        if cp <= 0.0:
            raise ValueError("specific heat must be positive")
        return cp * (temperature - reference_temperature_K)
    table_temperature, table_cp = (np.asarray(value, dtype=float) for value in specific_heat_J_kgK)
    if (table_temperature.ndim != 1 or table_cp.shape != table_temperature.shape
            or np.any(np.diff(table_temperature) <= 0.0) or np.any(table_cp <= 0.0)):
        raise ValueError("invalid temperature-dependent Cp table")
    lower = np.minimum(temperature, reference_temperature_K)
    upper = np.maximum(temperature, reference_temperature_K)
    if np.any(lower < table_temperature[0]) or np.any(upper > table_temperature[-1]):
        raise ValueError("temperature outside Cp integration range")
    result = np.empty_like(temperature)
    for index, (lo, hi) in enumerate(zip(lower.flat, upper.flat, strict=True)):
        knots = np.concatenate(([lo], table_temperature[(table_temperature > lo) & (table_temperature < hi)], [hi]))
        values = np.interp(knots, table_temperature, table_cp)
        magnitude = float(np.trapezoid(values, knots))
        result.flat[index] = magnitude if temperature.flat[index] >= reference_temperature_K else -magnitude
    return result


def stored_sensible_energy_J(mesh, active_element_ids, nodal_temperatures_K,
                             density_kg_m3: float, reference_temperature_K: float,
                             specific_heat_J_kgK) -> float:
    if density_kg_m3 <= 0.0:
        raise ValueError("density must be positive")
    weights = active_nodal_volume_weights_m3(mesh, active_element_ids)
    enthalpy = specific_sensible_enthalpy_J_kg(
        nodal_temperatures_K, reference_temperature_K, specific_heat_J_kgK
    )
    return float(density_kg_m3 * np.dot(weights, enthalpy))


@dataclass(frozen=True)
class DepositionEnergyBalance:
    laser_energy_J: float
    boundary_loss_energy_J: float
    birth_sensible_energy_J: float
    stored_sensible_energy_J: float
    numerical_residual_J: float
    relative_residual: float

    @classmethod
    def evaluate(cls, *, laser_energy_J: float, boundary_loss_energy_J: float,
                 birth_sensible_energy_J: float, stored_sensible_energy_J: float,
                 initial_stored_sensible_energy_J: float) -> "DepositionEnergyBalance":
        expected = (initial_stored_sensible_energy_J + laser_energy_J
                    + birth_sensible_energy_J - boundary_loss_energy_J)
        residual = stored_sensible_energy_J - expected
        scale = max(abs(laser_energy_J) + abs(birth_sensible_energy_J)
                    + abs(initial_stored_sensible_energy_J), 1.0e-30)
        return cls(laser_energy_J, boundary_loss_energy_J, birth_sensible_energy_J,
                   stored_sensible_energy_J, residual, abs(residual) / scale)
