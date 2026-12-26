"""Temperature-dependent structural tables with explicit CTE semantics."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from .structural_schema import StructuralProvenanceClass


class CTEDefinitionType(StrEnum):
    SECANT = "SECANT"
    INSTANTANEOUS = "INSTANTANEOUS"


@dataclass(frozen=True)
class StructuralPropertyTable:
    name: str
    temperatures_K: tuple[float, ...]
    values_SI: tuple[float, ...]
    unit_SI: str
    provenance: StructuralProvenanceClass
    original_source: str
    uncertainty: str | None = None
    interpolation: str = "linear"

    def validate(self) -> None:
        temperatures = np.asarray(self.temperatures_K, dtype=float)
        values = np.asarray(self.values_SI, dtype=float)
        if temperatures.ndim != 1 or temperatures.size < 2 or temperatures.size != values.size:
            raise ValueError(f"{self.name} requires equal temperature/value arrays with at least two points")
        if not np.all(np.isfinite(temperatures)) or not np.all(np.isfinite(values)):
            raise ValueError(f"{self.name} contains non-finite data")
        if np.any(np.diff(temperatures) <= 0.0):
            raise ValueError(f"{self.name} temperatures must be strictly increasing")
        if self.interpolation != "linear":
            raise ValueError(f"{self.name} supports linear interpolation only in Phase 4B")
        if not self.unit_SI.strip():
            raise ValueError(f"{self.name} requires an explicit SI unit")
        required_units = {
            "youngs_modulus": "Pa",
            "poissons_ratio": "1",
            "thermal_expansion": "1/K",
        }
        if self.name in required_units and self.unit_SI != required_units[self.name]:
            raise ValueError(
                f"{self.name} requires SI unit {required_units[self.name]}, got {self.unit_SI}"
            )
        if not self.original_source.strip():
            raise ValueError(f"{self.name} requires an original source")
        if self.name == "youngs_modulus" and np.any(values <= 0.0):
            raise ValueError("Young's modulus values must be positive")
        if self.name == "poissons_ratio" and np.any((values <= -1.0) | (values >= 0.5)):
            raise ValueError("Poisson's ratio values must lie between -1 and 0.5")

    @property
    def range_K(self) -> tuple[float, float]:
        return self.temperatures_K[0], self.temperatures_K[-1]

    def evaluate(self, temperature_K: float) -> float:
        self.validate()
        low, high = self.range_K
        if temperature_K < low or temperature_K > high:
            raise ValueError(
                f"STRUCTURAL_PROPERTY_RANGE_EXCEEDED: {self.name} at {temperature_K} K outside [{low}, {high}] K"
            )
        return float(np.interp(temperature_K, self.temperatures_K, self.values_SI))


@dataclass(frozen=True)
class TemperatureDependentStructuralMaterial:
    material_id: str
    name: str
    youngs_modulus: StructuralPropertyTable
    poissons_ratio: StructuralPropertyTable
    thermal_expansion: StructuralPropertyTable
    cte_definition_type: CTEDefinitionType
    reference_temperature_K: float
    cte_definition_temperature_K: float
    provenance: StructuralProvenanceClass
    source_status: str
    notes: str = ""

    def validate(self) -> None:
        for table in (self.youngs_modulus, self.poissons_ratio, self.thermal_expansion):
            table.validate()
        if not self.material_id.strip() or not self.name.strip():
            raise ValueError("material_id and name are required")
        if not self.source_status.strip():
            raise ValueError("source_status is required")
        if not np.isfinite(self.reference_temperature_K) or not np.isfinite(
            self.cte_definition_temperature_K
        ):
            raise ValueError("reference and CTE definition temperatures must be finite")
        if self.cte_definition_type is CTEDefinitionType.SECANT and not np.isclose(
            self.cte_definition_temperature_K, self.reference_temperature_K
        ):
            raise ValueError("SECANT CTE definition temperature must equal REFT in Phase 4B; convert first")
        common_low = max(table.range_K[0] for table in self.tables)
        common_high = min(table.range_K[1] for table in self.tables)
        if common_low > self.reference_temperature_K or common_high < self.reference_temperature_K:
            raise ValueError("reference temperature lies outside the common structural-property range")

    @property
    def tables(self) -> tuple[StructuralPropertyTable, ...]:
        return self.youngs_modulus, self.poissons_ratio, self.thermal_expansion

    @property
    def common_range_K(self) -> tuple[float, float]:
        return (
            max(table.range_K[0] for table in self.tables),
            min(table.range_K[1] for table in self.tables),
        )

    def assess_range(self, minimum_K: float, maximum_K: float) -> dict[str, object]:
        details = {}
        passed = True
        for table in self.tables:
            low, high = table.range_K
            table_pass = minimum_K >= low and maximum_K <= high
            details[table.name] = {"valid_min_K": low, "valid_max_K": high, "pass": table_pass}
            passed &= table_pass
        return {
            "applied_min_K": minimum_K,
            "applied_max_K": maximum_K,
            "policy": "NO_EXTRAPOLATION",
            "status": "PASS" if passed else "STRUCTURAL_PROPERTY_RANGE_EXCEEDED",
            "properties": details,
        }


def accumulated_strain_from_instantaneous(
    temperatures_K: tuple[float, ...],
    instantaneous_1_per_K: tuple[float, ...],
    reference_temperature_K: float,
    target_temperature_K: float,
) -> float:
    """Integrate a piecewise-linear instantaneous CTE without extrapolation."""
    table = StructuralPropertyTable(
        "instantaneous_cte", temperatures_K, instantaneous_1_per_K, "1/K",
        StructuralProvenanceClass.BENCHMARK, "analytical conversion",
    )
    table.validate()
    low, high = table.range_K
    if not (low <= reference_temperature_K <= high and low <= target_temperature_K <= high):
        raise ValueError("STRUCTURAL_PROPERTY_RANGE_EXCEEDED: CTE integration bound")
    if target_temperature_K == reference_temperature_K:
        return 0.0
    sign = 1.0
    start, stop = reference_temperature_K, target_temperature_K
    if stop < start:
        start, stop, sign = stop, start, -1.0
    internal = [value for value in temperatures_K if start < value < stop]
    points = np.asarray([start, *internal, stop], dtype=float)
    values = np.interp(points, temperatures_K, instantaneous_1_per_K)
    return sign * float(np.trapezoid(values, points))


def instantaneous_to_secant(
    temperatures_K: tuple[float, ...],
    instantaneous_1_per_K: tuple[float, ...],
    reference_temperature_K: float,
) -> tuple[float, ...]:
    result = []
    reference_value = float(np.interp(reference_temperature_K, temperatures_K, instantaneous_1_per_K))
    for temperature in temperatures_K:
        if np.isclose(temperature, reference_temperature_K):
            result.append(reference_value)
        else:
            strain = accumulated_strain_from_instantaneous(
                temperatures_K, instantaneous_1_per_K, reference_temperature_K, temperature
            )
            result.append(strain / (temperature - reference_temperature_K))
    return tuple(result)


def structural_table_commands(
    material: TemperatureDependentStructuralMaterial, material_number: int = 1
) -> list[str]:
    material.validate()
    labels = (
        ("EX", material.youngs_modulus),
        ("PRXY", material.poissons_ratio),
        ("ALPX" if material.cte_definition_type is CTEDefinitionType.SECANT else "CTEX",
         material.thermal_expansion),
    )
    commands = [f"MP,REFT,{material_number},{material.reference_temperature_K:.16g}"]
    for label, table in labels:
        commands.append("MPTEMP")
        for start in range(0, len(table.temperatures_K), 6):
            values = ",".join(f"{value:.16g}" for value in table.temperatures_K[start:start+6])
            commands.append(f"MPTEMP,{start+1},{values}")
        for start in range(0, len(table.values_SI), 6):
            values = ",".join(f"{value:.16g}" for value in table.values_SI[start:start+6])
            commands.append(f"MPDATA,{label},{material_number},{start+1},{values}")
    return commands
