"""Explicit reaction-enthalpy mass-basis conversions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np


class ReactionHeatBasis(StrEnum):
    PER_MASS_OF_RESIN = "PER_MASS_OF_RESIN"
    PER_MASS_OF_COMPOSITE = "PER_MASS_OF_COMPOSITE"


@dataclass(frozen=True)
class ReactionHeatModel:
    total_enthalpy_J_kg: float
    basis: ReactionHeatBasis
    resin_mass_fraction: float | None = None
    provenance: str = "BENCHMARK"

    def validate(self) -> None:
        if self.total_enthalpy_J_kg <= 0.0 or self.provenance != "BENCHMARK":
            raise ValueError("invalid benchmark reaction enthalpy")
        if self.basis is ReactionHeatBasis.PER_MASS_OF_RESIN:
            if self.resin_mass_fraction is None or not 0.0 < self.resin_mass_fraction <= 1.0:
                raise ValueError("PER_MASS_OF_RESIN requires resin_mass_fraction")
        elif self.basis is ReactionHeatBasis.PER_MASS_OF_COMPOSITE:
            if self.resin_mass_fraction is not None:
                raise ValueError("PER_MASS_OF_COMPOSITE must not apply a resin fraction")
        else:
            raise ValueError("reaction heat basis is required")

    @property
    def composite_specific_enthalpy_J_kg(self) -> float:
        self.validate()
        if self.basis is ReactionHeatBasis.PER_MASS_OF_RESIN:
            assert self.resin_mass_fraction is not None
            return self.resin_mass_fraction * self.total_enthalpy_J_kg
        return self.total_enthalpy_J_kg

    def specific_heat_flow_W_kg_basis(self, cure_rate_s):
        self.validate()
        return self.total_enthalpy_J_kg * np.asarray(cure_rate_s, dtype=float)

    def volumetric_heat_generation_W_m3(self, density_composite_kg_m3: float, cure_rate_s):
        if density_composite_kg_m3 <= 0.0:
            raise ValueError("composite density must be positive")
        return (
            density_composite_kg_m3
            * self.composite_specific_enthalpy_J_kg
            * np.asarray(cure_rate_s, dtype=float)
        )
