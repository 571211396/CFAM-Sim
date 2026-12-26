"""Shared MAPDL adapter for solver-independent material orientation fields."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .fiber_path import local_euler_angles_degrees


def _number(value: float) -> str:
    return f"{value:.16g}"


@dataclass(frozen=True)
class MapdlOrientationField:
    """MAPDL coordinate-system representation of one physical orientation field.

    The input rotations use columns ``axis1, axis2, axis3`` in global Cartesian
    components.  The same object can be consumed by thermal and structural
    element builders, which makes cross-physics identity directly auditable.
    """

    coordinate_ids: tuple[int, ...]
    commands: tuple[str, ...]
    rotations: tuple[np.ndarray, ...]


def build_mapdl_orientation_field(
    rotations: Sequence[np.ndarray], *, first_coordinate_id: int = 11
) -> MapdlOrientationField:
    if first_coordinate_id < 11:
        raise ValueError("user material coordinate-system IDs must start at 11 or higher")
    unique: dict[tuple[float, ...], int] = {}
    commands: list[str] = []
    coordinate_ids: list[int] = []
    normalized: list[np.ndarray] = []
    for raw in rotations:
        rotation = np.asarray(raw, dtype=float)
        if rotation.shape != (3, 3):
            raise ValueError("each material rotation must be 3x3")
        error = float(np.max(np.abs(rotation.T @ rotation - np.eye(3))))
        if error > 1.0e-10 or np.linalg.det(rotation) <= 0.0:
            raise ValueError("material rotation must be orthonormal and right handed")
        key = tuple(np.round(rotation.ravel(), decimals=13))
        if key not in unique:
            coordinate_id = first_coordinate_id + len(unique)
            angles = local_euler_angles_degrees(rotation)
            commands.extend((
                "CSYS,0",
                f"LOCAL,{coordinate_id},CART,0,0,0,"
                f"{_number(angles[0])},{_number(angles[1])},{_number(angles[2])}",
            ))
            unique[key] = coordinate_id
        coordinate_ids.append(unique[key])
        normalized.append(rotation.copy())
    commands.append("CSYS,0")
    return MapdlOrientationField(
        tuple(coordinate_ids), tuple(commands), tuple(normalized)
    )
