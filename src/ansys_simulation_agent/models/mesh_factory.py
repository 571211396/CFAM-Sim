"""Configuration-driven mesh construction for thermal validation cases."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from ansys_simulation_agent.models.thermal_block import StructuredThermalBlock


def segmented_axis(boundaries_m: Sequence[float], counts: Sequence[int]) -> np.ndarray:
    """Create a strictly increasing axis from physical segment boundaries."""
    if len(boundaries_m) != len(counts) + 1:
        raise ValueError("segment boundaries must have one more entry than counts")
    pieces: list[np.ndarray] = []
    for index, count in enumerate(counts):
        if not isinstance(count, int) or count <= 0:
            raise ValueError("segment counts must be positive integers")
        piece = np.linspace(boundaries_m[index], boundaries_m[index + 1], count + 1)
        pieces.append(piece if index == 0 else piece[1:])
    axis = np.concatenate(pieces)
    if np.any(np.diff(axis) <= 0.0):
        raise ValueError("segment boundaries must be strictly increasing")
    return axis


def build_thermal_mesh(
    geometry: Mapping[str, float], mesh_config: Mapping[str, object]
) -> StructuredThermalBlock:
    kind = str(mesh_config.get("kind", "uniform"))
    if kind == "uniform":
        return StructuredThermalBlock(
            float(geometry["length_x_m"]),
            float(geometry["length_y_m"]),
            float(geometry["length_z_m"]),
            int(mesh_config["nx"]),
            int(mesh_config["ny"]),
            int(mesh_config["nz"]),
        )
    if kind != "coordinate_local":
        raise ValueError(f"unsupported mesh kind: {kind}")
    x = segmented_axis(mesh_config["x_boundaries_m"], mesh_config["x_counts"])
    y = segmented_axis(mesh_config["y_boundaries_m"], mesh_config["y_counts"])
    z = segmented_axis(mesh_config["z_boundaries_m"], mesh_config["z_counts"])
    expected = (
        (-float(geometry["length_x_m"]) / 2.0, float(geometry["length_x_m"]) / 2.0),
        (-float(geometry["length_y_m"]) / 2.0, float(geometry["length_y_m"]) / 2.0),
        (-float(geometry["length_z_m"]) / 2.0, float(geometry["length_z_m"]) / 2.0),
    )
    for axis, limits in zip((x, y, z), expected, strict=True):
        if not np.allclose((axis[0], axis[-1]), limits, rtol=0.0, atol=1e-15):
            raise ValueError("local mesh boundaries do not span configured geometry")
    return StructuredThermalBlock.from_coordinate_axes(x, y, z)
