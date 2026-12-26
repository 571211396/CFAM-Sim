"""Traceable structural-material records for sequential coupling."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class StructuralProvenanceClass(StrEnum):
    MEASURED = "MEASURED"
    LITERATURE = "LITERATURE"
    CALIBRATED = "CALIBRATED"
    ASSUMED = "ASSUMED"
    BENCHMARK = "BENCHMARK"


@dataclass(frozen=True)
class StructuralProperty:
    name: str
    value_SI: float
    unit_SI: str
    provenance: StructuralProvenanceClass
    source: str
    temperatures_K: tuple[float, ...] = ()
    temperature_values_SI: tuple[float, ...] = ()
    interpolation: str = "linear"

    @property
    def has_temperature_curve(self) -> bool:
        return bool(self.temperatures_K)


@dataclass(frozen=True)
class ThermalExpansionDefinition:
    coefficient_per_K: float
    reference_temperature_K: float
    coefficient_type: str
    provenance: StructuralProvenanceClass
    source: str
    temperatures_K: tuple[float, ...] = ()
    coefficients_per_K: tuple[float, ...] = ()
    interpolation: str = "linear"


@dataclass(frozen=True)
class StructuralMaterialDefinition:
    material_id: str
    name: str
    symmetry: str
    youngs_modulus: StructuralProperty
    poissons_ratio: StructuralProperty
    thermal_expansion: ThermalExpansionDefinition
    yield_strength: StructuralProperty | None = None
    plastic_hardening: tuple[tuple[float, float], ...] = ()
    notes: str = ""

    def validate(self) -> None:
        if self.symmetry != "isotropic":
            raise ValueError("Phase 4A supports isotropic structural benchmark material only")
        if self.youngs_modulus.value_SI <= 0.0:
            raise ValueError("Young's modulus must be positive")
        if not -1.0 < self.poissons_ratio.value_SI < 0.5:
            raise ValueError("Poisson's ratio must lie between -1 and 0.5")
        if self.thermal_expansion.coefficient_type != "ALPX":
            raise ValueError("Phase 4A requires an explicit ALPX secant definition")
        if self.thermal_expansion.coefficient_per_K <= 0.0:
            raise ValueError("thermal expansion coefficient must be positive")
        for prop in (self.youngs_modulus, self.poissons_ratio):
            if bool(prop.temperatures_K) != bool(prop.temperature_values_SI):
                raise ValueError(f"{prop.name} temperature curve axes must be provided together")
            if prop.temperatures_K and len(prop.temperatures_K) != len(prop.temperature_values_SI):
                raise ValueError(f"{prop.name} temperature curve lengths differ")
        expansion = self.thermal_expansion
        if bool(expansion.temperatures_K) != bool(expansion.coefficients_per_K):
            raise ValueError("thermal-expansion curve axes must be provided together")
        if expansion.temperatures_K and len(expansion.temperatures_K) != len(expansion.coefficients_per_K):
            raise ValueError("thermal-expansion curve lengths differ")
        provenances = (
            self.youngs_modulus.provenance,
            self.poissons_ratio.provenance,
            self.thermal_expansion.provenance,
        )
        if any(item is not StructuralProvenanceClass.BENCHMARK for item in provenances):
            raise ValueError("Phase 4A material properties must all be BENCHMARK")
