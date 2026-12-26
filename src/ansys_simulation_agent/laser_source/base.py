"""General laser-source interface separated from toolpath and solver."""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

from numpy.typing import ArrayLike


@runtime_checkable
class LaserSource(Protocol):
    power_W: float
    absorptivity: float

    @property
    def absorbed_power_W(self) -> float: ...

    def with_position(self, laser_position_m: Sequence[float]) -> "LaserSource": ...

    def q(self, x_m: ArrayLike, y_m: ArrayLike): ...
