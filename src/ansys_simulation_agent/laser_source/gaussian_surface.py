"""Energy-auditable Gaussian surface laser source in SI units."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, pi
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class DiscretePowerAudit:
    """Power accounting for a piecewise-constant surface discretization."""

    target_absorbed_power_W: float
    raw_discrete_power_W: float
    normalization_factor: float
    corrected_power_W: float
    raw_relative_error: float
    corrected_relative_error: float
    normalization_deviation_limit: float
    mesh_resolution_ok: bool


class GaussianSurfaceSource:
    r"""Circular Gaussian surface flux with a finite radial cutoff.

    The intensity law is

    .. math::

       q(r) = \frac{2\eta P}{\pi r_0^2}
              \exp\left(-\frac{2r^2}{r_0^2}\right),

    where ``beam_radius_m`` is the **1/e^2 intensity radius** ``r0``.  Power is
    in W, coordinates and radii are in m, and returned heat flux is in W/m^2.
    """

    def __init__(
        self,
        power_W: float,
        absorptivity: float,
        beam_radius_m: float,
        laser_position_m: Sequence[float],
        cutoff_radius: float | None = None,
    ) -> None:
        if not np.isfinite(power_W) or power_W <= 0.0:
            raise ValueError("power_W must be finite and positive")
        if not np.isfinite(absorptivity) or not 0.0 < absorptivity <= 1.0:
            raise ValueError("absorptivity must be in (0, 1]")
        if not np.isfinite(beam_radius_m) or beam_radius_m <= 0.0:
            raise ValueError("beam_radius_m must be finite and positive")
        if len(laser_position_m) != 3:
            raise ValueError("laser_position_m must contain exactly x, y, z")
        position = tuple(float(value) for value in laser_position_m)
        if not all(np.isfinite(position)):
            raise ValueError("laser_position_m must contain finite values")
        resolved_cutoff = (
            3.0 * float(beam_radius_m)
            if cutoff_radius is None
            else float(cutoff_radius)
        )
        if not np.isfinite(resolved_cutoff) or resolved_cutoff <= 0.0:
            raise ValueError("cutoff_radius must be finite and positive")

        self.power_W = float(power_W)
        self.absorptivity = float(absorptivity)
        self.beam_radius_m = float(beam_radius_m)
        self.laser_position_m = position
        self.cutoff_radius = resolved_cutoff

    @property
    def absorbed_power_W(self) -> float:
        """Total absorbed power before radial truncation."""
        return self.absorptivity * self.power_W

    @property
    def peak_flux_W_m2(self) -> float:
        """Heat flux at the beam center."""
        return 2.0 * self.absorbed_power_W / (pi * self.beam_radius_m**2)

    @property
    def cutoff_radius_ratio(self) -> float:
        """Cutoff radius divided by the 1/e^2 beam radius."""
        return self.cutoff_radius / self.beam_radius_m

    @property
    def retained_power_fraction(self) -> float:
        """Exact continuous power fraction inside the circular cutoff."""
        ratio = self.cutoff_radius_ratio
        return 1.0 - exp(-2.0 * ratio**2)

    @property
    def truncated_power_fraction(self) -> float:
        """Exact continuous power fraction removed by the cutoff."""
        return 1.0 - self.retained_power_fraction

    @property
    def continuous_power_within_cutoff_W(self) -> float:
        return self.absorbed_power_W * self.retained_power_fraction

    def with_position(self, laser_position_m: Sequence[float]) -> "GaussianSurfaceSource":
        """Return an identical source centered at a new toolpath position."""
        return GaussianSurfaceSource(
            power_W=self.power_W,
            absorptivity=self.absorptivity,
            beam_radius_m=self.beam_radius_m,
            laser_position_m=laser_position_m,
            cutoff_radius=self.cutoff_radius,
        )

    def q(self, x_m: ArrayLike, y_m: ArrayLike) -> float | NDArray[np.float64]:
        """Evaluate cutoff Gaussian heat flux in W/m^2 at surface coordinates."""
        x = np.asarray(x_m, dtype=float)
        y = np.asarray(y_m, dtype=float)
        dx = x - self.laser_position_m[0]
        dy = y - self.laser_position_m[1]
        radius_squared = dx * dx + dy * dy
        flux = self.peak_flux_W_m2 * np.exp(
            -2.0 * radius_squared / self.beam_radius_m**2
        )
        flux = np.where(radius_squared <= self.cutoff_radius**2, flux, 0.0)
        if flux.ndim == 0:
            return float(flux)
        return flux

    def normalize_discrete_flux(
        self,
        x_m: ArrayLike,
        y_m: ArrayLike,
        areas_m2: ArrayLike,
        *,
        normalization_deviation_limit: float = 0.05,
    ) -> tuple[NDArray[np.float64], DiscretePowerAudit]:
        """Normalize centroid fluxes so their area sum equals absorbed power.

        The returned fluxes preserve the sampled Gaussian relative distribution.
        ``mesh_resolution_ok`` flags whether normalization is small enough under
        the predeclared limit; normalization never hides the raw audit values.
        """
        if normalization_deviation_limit <= 0.0:
            raise ValueError("normalization_deviation_limit must be positive")
        areas = np.asarray(areas_m2, dtype=float)
        if np.any(~np.isfinite(areas)) or np.any(areas <= 0.0):
            raise ValueError("areas_m2 must contain finite positive areas")
        raw_flux = np.asarray(self.q(x_m, y_m), dtype=float)
        if raw_flux.shape != areas.shape:
            raise ValueError("x_m, y_m, and areas_m2 must have matching shapes")
        raw_power = float(np.sum(raw_flux * areas, dtype=float))
        if not np.isfinite(raw_power) or raw_power <= 0.0:
            raise ValueError("discrete surface captures zero or invalid laser power")
        factor = self.absorbed_power_W / raw_power
        corrected_flux = raw_flux * factor
        corrected_power = float(np.sum(corrected_flux * areas, dtype=float))
        raw_relative_error = (raw_power - self.absorbed_power_W) / self.absorbed_power_W
        corrected_relative_error = (
            corrected_power - self.absorbed_power_W
        ) / self.absorbed_power_W
        audit = DiscretePowerAudit(
            target_absorbed_power_W=self.absorbed_power_W,
            raw_discrete_power_W=raw_power,
            normalization_factor=factor,
            corrected_power_W=corrected_power,
            raw_relative_error=raw_relative_error,
            corrected_relative_error=corrected_relative_error,
            normalization_deviation_limit=normalization_deviation_limit,
            mesh_resolution_ok=abs(factor - 1.0) <= normalization_deviation_limit,
        )
        return corrected_flux, audit
