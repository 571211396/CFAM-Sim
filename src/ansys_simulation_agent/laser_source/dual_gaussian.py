"""Auditable two-beam Gaussian superposition with no geometric inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .gaussian_surface import DiscretePowerAudit, GaussianSurfaceSource


@dataclass(frozen=True)
class DualDiscretePowerAudit:
    beam_a: DiscretePowerAudit
    beam_b: DiscretePowerAudit
    corrected_total_power_W: float
    target_total_absorbed_power_W: float
    corrected_total_relative_error: float
    mesh_resolution_ok: bool


class DualGaussianSurfaceSource:
    """Exactly two independently defined beams; total flux is their sum."""

    def __init__(self, beam_a: GaussianSurfaceSource, beam_b: GaussianSurfaceSource) -> None:
        if not isinstance(beam_a, GaussianSurfaceSource) or not isinstance(
            beam_b, GaussianSurfaceSource
        ):
            raise TypeError("both beams must be fully defined GaussianSurfaceSource objects")
        self.beam_a = beam_a
        self.beam_b = beam_b

    @property
    def absorbed_power_W(self) -> float:
        return self.beam_a.absorbed_power_W + self.beam_b.absorbed_power_W

    def q(self, x_m: ArrayLike, y_m: ArrayLike) -> float | NDArray[np.float64]:
        result = np.asarray(self.beam_a.q(x_m, y_m)) + np.asarray(self.beam_b.q(x_m, y_m))
        return float(result) if result.ndim == 0 else result

    def with_positions(
        self, beam_a_position_m: Sequence[float], beam_b_position_m: Sequence[float]
    ) -> "DualGaussianSurfaceSource":
        return DualGaussianSurfaceSource(
            self.beam_a.with_position(beam_a_position_m),
            self.beam_b.with_position(beam_b_position_m),
        )

    def normalize_discrete_flux(
        self,
        x_m: ArrayLike,
        y_m: ArrayLike,
        areas_m2: ArrayLike,
        *,
        normalization_deviation_limit: float = 0.05,
    ) -> tuple[NDArray[np.float64], DualDiscretePowerAudit]:
        flux_a, audit_a = self.beam_a.normalize_discrete_flux(
            x_m, y_m, areas_m2,
            normalization_deviation_limit=normalization_deviation_limit,
        )
        flux_b, audit_b = self.beam_b.normalize_discrete_flux(
            x_m, y_m, areas_m2,
            normalization_deviation_limit=normalization_deviation_limit,
        )
        total_flux = flux_a + flux_b
        areas = np.asarray(areas_m2, dtype=float)
        corrected = float(np.sum(total_flux * areas))
        target = self.absorbed_power_W
        relative = (corrected - target) / target
        return total_flux, DualDiscretePowerAudit(
            beam_a=audit_a,
            beam_b=audit_b,
            corrected_total_power_W=corrected,
            target_total_absorbed_power_W=target,
            corrected_total_relative_error=relative,
            mesh_resolution_ok=audit_a.mesh_resolution_ok and audit_b.mesh_resolution_ok,
        )
