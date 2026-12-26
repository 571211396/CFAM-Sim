"""Traceable orthotropic thermal material model for continuous-fiber media."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np


class ThermalMaterialSymmetry(StrEnum):
    ISOTROPIC = "ISOTROPIC"
    ORTHOTROPIC = "ORTHOTROPIC"
    TRANSVERSELY_ISOTROPIC = "TRANSVERSELY_ISOTROPIC"


class ThermalPropertyProvenance(StrEnum):
    BENCHMARK = "BENCHMARK"
    MEASURED = "MEASURED"
    MEASURED_LEGACY = "MEASURED_LEGACY"
    LITERATURE = "LITERATURE"
    ASSUMED = "ASSUMED"
    CALIBRATED = "CALIBRATED"
    MISSING = "MISSING"


PROPERTY_UNITS = {
    "k1": "W/(m*K)",
    "k2": "W/(m*K)",
    "k3": "W/(m*K)",
    "rho": "kg/m^3",
    "cp": "J/(kg*K)",
}
MAPDL_LABELS = {"k1": "KXX", "k2": "KYY", "k3": "KZZ", "rho": "DENS", "cp": "C"}


@dataclass(frozen=True)
class DirectionalThermalProperty:
    name: str
    temperatures_K: tuple[float, ...]
    values_SI: tuple[float, ...]
    unit_SI: str
    valid_min_K: float
    valid_max_K: float
    provenance: ThermalPropertyProvenance
    uncertainty: str
    measurement_direction: str
    original_source: str
    interpolation: str = "linear"

    def validate(self) -> None:
        if self.name not in PROPERTY_UNITS or self.unit_SI != PROPERTY_UNITS.get(self.name):
            raise ValueError(f"{self.name}: invalid property name or SI unit")
        temperatures = np.asarray(self.temperatures_K, dtype=float)
        values = np.asarray(self.values_SI, dtype=float)
        if temperatures.ndim != 1 or not temperatures.size or temperatures.size != values.size:
            raise ValueError(f"{self.name}: temperature/value arrays must align")
        if not np.all(np.isfinite(temperatures)) or np.any(np.diff(temperatures) <= 0.0):
            raise ValueError(f"{self.name}: temperatures must be finite, unique, and increasing")
        if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
            raise ValueError(f"{self.name}: values must be finite and positive")
        if self.valid_min_K >= self.valid_max_K:
            raise ValueError(f"{self.name}: invalid temperature range")
        if temperatures[0] < self.valid_min_K or temperatures[-1] > self.valid_max_K:
            raise ValueError(f"{self.name}: table lies outside the declared range")
        if self.interpolation != "linear":
            raise ValueError("Phase 4C-T permits explicit linear interpolation only")
        if not self.uncertainty.strip() or not self.measurement_direction.strip():
            raise ValueError(f"{self.name}: uncertainty and measurement direction are required")
        if not self.original_source.strip():
            raise ValueError(f"{self.name}: original source is required")

    def evaluate(self, temperature_K: float) -> float:
        self.validate()
        if temperature_K < self.valid_min_K or temperature_K > self.valid_max_K:
            raise ValueError(
                f"ORTHOTROPIC_THERMAL_RANGE_EXCEEDED: {self.name} at {temperature_K} K "
                f"outside [{self.valid_min_K}, {self.valid_max_K}] K"
            )
        return float(np.interp(temperature_K, self.temperatures_K, self.values_SI))


@dataclass(frozen=True)
class OrthotropicThermalMaterial:
    material_id: str
    name: str
    material_type: str
    symmetry: ThermalMaterialSymmetry
    properties: tuple[DirectionalThermalProperty, ...]
    source_status: str
    notes: str = ""

    @property
    def table_map(self) -> dict[str, DirectionalThermalProperty]:
        return {item.name: item for item in self.properties}

    @property
    def common_range_K(self) -> tuple[float, float]:
        return (
            max(item.valid_min_K for item in self.properties),
            min(item.valid_max_K for item in self.properties),
        )

    def validate(self) -> None:
        if self.material_type != "CONTINUOUS_FIBER_ORTHOTROPIC_THERMAL":
            raise ValueError("invalid Phase 4C-T material_type")
        if not self.material_id.strip() or not self.name.strip():
            raise ValueError("material_id and name are required")
        names = [item.name for item in self.properties]
        if sorted(names) != sorted(PROPERTY_UNITS) or len(set(names)) != len(names):
            raise ValueError("exactly k1, k2, k3, rho, and cp are required")
        for item in self.properties:
            item.validate()
        low, high = self.common_range_K
        if low >= high:
            raise ValueError("thermal properties have no common validity interval")
        k1, k2, k3 = (self.table_map[name] for name in ("k1", "k2", "k3"))
        same_grid = k1.temperatures_K == k2.temperatures_K == k3.temperatures_K
        if self.symmetry is ThermalMaterialSymmetry.ISOTROPIC:
            if not same_grid or not (k1.values_SI == k2.values_SI == k3.values_SI):
                raise ValueError("ISOTROPIC requires identical directional conductivity tables")
        elif self.symmetry is ThermalMaterialSymmetry.TRANSVERSELY_ISOTROPIC:
            if k2.temperatures_K != k3.temperatures_K or k2.values_SI != k3.values_SI:
                raise ValueError("TRANSVERSELY_ISOTROPIC explicitly requires k2 == k3")
        elif self.symmetry is not ThermalMaterialSymmetry.ORTHOTROPIC:
            raise ValueError("unsupported thermal material symmetry")

    def value(self, name: str, temperature_K: float) -> float:
        self.validate()
        return self.table_map[name].evaluate(temperature_K)

    def assess_range(self, minimum_K: float, maximum_K: float) -> dict[str, object]:
        self.validate()
        details: dict[str, object] = {}
        passed = True
        for item in self.properties:
            ok = minimum_K >= item.valid_min_K and maximum_K <= item.valid_max_K
            details[item.name] = {
                "valid_min_K": item.valid_min_K,
                "valid_max_K": item.valid_max_K,
                "pass": ok,
            }
            passed &= ok
        return {
            "applied_min_K": minimum_K,
            "applied_max_K": maximum_K,
            "policy": "NO_EXTRAPOLATION",
            "status": "PASS" if passed else "ORTHOTROPIC_THERMAL_RANGE_EXCEEDED",
            "properties": details,
        }


def conductivity_tensor_global(
    conductivities_W_mK: tuple[float, float, float], material_axes_global: np.ndarray
) -> np.ndarray:
    rotation = np.asarray(material_axes_global, dtype=float)
    if rotation.shape != (3, 3) or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1.0e-10):
        raise ValueError("material axes must be a 3x3 orthonormal rotation")
    return rotation @ np.diag(np.asarray(conductivities_W_mK, dtype=float)) @ rotation.T


def heat_flux_global(
    conductivities_W_mK: tuple[float, float, float],
    material_axes_global: np.ndarray,
    temperature_gradient_K_m: np.ndarray,
) -> np.ndarray:
    return -conductivity_tensor_global(conductivities_W_mK, material_axes_global) @ np.asarray(
        temperature_gradient_K_m, dtype=float
    )


def _number(value: float) -> str:
    return f"{value:.16g}"


def orthotropic_thermal_mapdl_commands(
    material: OrthotropicThermalMaterial, *, material_number: int = 1
) -> tuple[list[str], dict[str, object]]:
    material.validate()
    low, high = material.common_range_K
    grid = sorted({low, high} | {
        temperature
        for item in material.properties
        for temperature in item.temperatures_K
        if low <= temperature <= high
    })
    commands = ["MPTEMP"]
    for start in range(0, len(grid), 6):
        commands.append(
            f"MPTEMP,{start + 1}," + ",".join(_number(value) for value in grid[start:start + 6])
        )
    serialized: dict[str, list[float]] = {}
    for name in ("k1", "k2", "k3", "rho", "cp"):
        item = material.table_map[name]
        values = [item.evaluate(value) for value in grid]
        serialized[name] = values
        for start in range(0, len(values), 6):
            commands.append(
                f"MPDATA,{MAPDL_LABELS[name]},{material_number},{start + 1},"
                + ",".join(_number(value) for value in values[start:start + 6])
            )
    commands.append(f"MPLIST,{material_number}")
    audit = {
        "material_id": material.material_id,
        "symmetry": material.symmetry.value,
        "temperatures_K": grid,
        "temperature_point_count": len(grid),
        "property_point_counts": {name: len(values) for name, values in serialized.items()},
        "serialized_values": serialized,
        "strictly_increasing": all(right > left for left, right in zip(grid, grid[1:])),
        "unique_temperatures": len(grid) == len(set(grid)),
        "no_missing_final_entries": all(len(values) == len(grid) for values in serialized.values()),
    }
    return commands, audit
