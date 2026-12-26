"""Reserved volumetric Beer-Lambert source contract for a later phase."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VolumetricBeerLambertSource:
    power_W: float
    absorptivity: float
    beam_radius_m: float
    absorption_coefficient_per_m: float

    def __post_init__(self) -> None:
        if self.power_W <= 0.0 or self.beam_radius_m <= 0.0:
            raise ValueError("power and beam radius must be positive")
        if not 0.0 < self.absorptivity <= 1.0:
            raise ValueError("absorptivity must be in (0, 1]")
        if self.absorption_coefficient_per_m <= 0.0:
            raise ValueError("absorption coefficient must be positive")

    @property
    def implemented(self) -> bool:
        return False

    def volumetric_heat_generation_W_m3(self, *args, **kwargs):
        raise NotImplementedError(
            "VolumetricBeerLambertSource is an interface stub; no Phase 3A solver route exists"
        )
