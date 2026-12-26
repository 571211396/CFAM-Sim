"""Independent physics switches for the Simulation Agent."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PhysicsRouter:
    thermal: bool = True
    laser: bool = True
    orthotropic_thermal: bool = False
    deposition: bool = False
    thermo_mechanical: bool = False
    orthotropic_structural: bool = False
    cure: bool = False

    def validate(self) -> None:
        if not self.thermal and any((self.laser, self.orthotropic_thermal, self.deposition,
                                     self.thermo_mechanical, self.cure)):
            raise ValueError("thermal-dependent modules require thermal=true")
        if self.orthotropic_structural and not self.thermo_mechanical:
            raise ValueError("orthotropic structural requires thermo_mechanical=true")

    def to_dict(self) -> dict[str, bool]:
        self.validate()
        return {
            "thermal": self.thermal, "laser": self.laser,
            "orthotropic_thermal": self.orthotropic_thermal,
            "deposition": self.deposition, "thermo_mechanical": self.thermo_mechanical,
            "orthotropic_structural": self.orthotropic_structural, "cure": self.cure,
        }
