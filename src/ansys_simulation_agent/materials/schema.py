"""Solver-independent thermal material schema in SI units."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class ProvenanceClass(StrEnum):
    MEASURED = "MEASURED"
    MEASURED_LEGACY = "MEASURED_LEGACY"
    LITERATURE = "LITERATURE"
    CALIBRATED = "CALIBRATED"
    ASSUMED = "ASSUMED"


@dataclass(frozen=True)
class PropertyProvenance:
    classification: ProvenanceClass
    citation: str | None = None
    doi: str | None = None
    measurement_method: str | None = None
    sample_state: str | None = None
    calibration_case_ids: tuple[str, ...] = ()
    calibration_objective: str | None = None
    assumption_reason: str | None = None
    source_status: str | None = None
    raw_data_available: bool | None = None
    uncertainty_available: bool | None = None
    legacy_source_sha256: str | None = None


@dataclass(frozen=True)
class TabulatedProperty:
    name: str
    temperatures_K: tuple[float, ...]
    values_SI: tuple[float, ...]
    unit_SI: str
    valid_min_K: float
    valid_max_K: float
    provenance: PropertyProvenance
    original_unit: str | None = None
    interpolation: str = "linear"

    @property
    def is_constant(self) -> bool:
        return len(self.values_SI) == 1


@dataclass(frozen=True)
class MaterialDefinition:
    material_id: str
    name: str
    symmetry: str
    rho: TabulatedProperty
    cp: TabulatedProperty
    kx: TabulatedProperty
    ky: TabulatedProperty
    kz: TabulatedProperty
    notes: str = ""

    @property
    def properties(self) -> tuple[TabulatedProperty, ...]:
        return self.rho, self.cp, self.kx, self.ky, self.kz

    @property
    def validity_range_K(self) -> tuple[float, float]:
        return (
            max(item.valid_min_K for item in self.properties),
            min(item.valid_max_K for item in self.properties),
        )

    @property
    def assumed_properties(self) -> tuple[str, ...]:
        return tuple(
            item.name
            for item in self.properties
            if item.provenance.classification is ProvenanceClass.ASSUMED
        )
