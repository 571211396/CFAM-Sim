"""Generated structured topology for the synthetic thermal block."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class SurfaceQuad:
    node_ids: tuple[int, int, int, int]
    centroid_m: tuple[float, float, float]
    area_m2: float
    boundary: str


class StructuredThermalBlock:
    """Orthogonal hexahedral mesh generated from dimensions and counts.

    IDs are deterministic runtime handles derived from topology.  No physical
    selection depends on a fixed ID or on ID arithmetic.
    """

    def __init__(
        self,
        length_x_m: float,
        length_y_m: float,
        length_z_m: float,
        nx: int,
        ny: int,
        nz: int,
    ) -> None:
        dimensions = (length_x_m, length_y_m, length_z_m)
        counts = (nx, ny, nz)
        if any(not np.isfinite(value) or value <= 0.0 for value in dimensions):
            raise ValueError("block dimensions must be finite and positive")
        if any(not isinstance(value, int) or value <= 0 for value in counts):
            raise ValueError("mesh counts must be positive integers")
        self._initialize(
            np.linspace(-length_x_m / 2.0, length_x_m / 2.0, nx + 1),
            np.linspace(-length_y_m / 2.0, length_y_m / 2.0, ny + 1),
            np.linspace(-length_z_m / 2.0, length_z_m / 2.0, nz + 1),
        )

    @classmethod
    def from_coordinate_axes(
        cls,
        x_coordinates_m: NDArray[np.float64] | list[float],
        y_coordinates_m: NDArray[np.float64] | list[float],
        z_coordinates_m: NDArray[np.float64] | list[float],
    ) -> "StructuredThermalBlock":
        """Build an orthogonal mesh from coordinate-driven, nonuniform axes."""
        instance = cls.__new__(cls)
        instance._initialize(
            np.asarray(x_coordinates_m, dtype=float),
            np.asarray(y_coordinates_m, dtype=float),
            np.asarray(z_coordinates_m, dtype=float),
        )
        return instance

    def _initialize(
        self,
        x_coordinates_m: NDArray[np.float64],
        y_coordinates_m: NDArray[np.float64],
        z_coordinates_m: NDArray[np.float64],
    ) -> None:
        axes = (x_coordinates_m, y_coordinates_m, z_coordinates_m)
        if any(axis.ndim != 1 or axis.size < 2 for axis in axes):
            raise ValueError("coordinate axes must be one-dimensional with at least two nodes")
        if any(not np.all(np.isfinite(axis)) or np.any(np.diff(axis) <= 0.0) for axis in axes):
            raise ValueError("coordinate axes must be finite and strictly increasing")
        self.x_coordinates_m = np.asarray(x_coordinates_m, dtype=float)
        self.y_coordinates_m = np.asarray(y_coordinates_m, dtype=float)
        self.z_coordinates_m = np.asarray(z_coordinates_m, dtype=float)
        self.nx = self.x_coordinates_m.size - 1
        self.ny = self.y_coordinates_m.size - 1
        self.nz = self.z_coordinates_m.size - 1
        self.length_x_m = float(self.x_coordinates_m[-1] - self.x_coordinates_m[0])
        self.length_y_m = float(self.y_coordinates_m[-1] - self.y_coordinates_m[0])
        self.length_z_m = float(self.z_coordinates_m[-1] - self.z_coordinates_m[0])
        self.element_widths_x_m = np.diff(self.x_coordinates_m)
        self.element_widths_y_m = np.diff(self.y_coordinates_m)
        self.element_widths_z_m = np.diff(self.z_coordinates_m)
        # Backward-compatible scalar handles denote the smallest/local refined size.
        self.dx_m = float(np.min(self.element_widths_x_m))
        self.dy_m = float(np.min(self.element_widths_y_m))
        self.dz_m = float(np.min(self.element_widths_z_m))

        nodes: list[tuple[float, float, float]] = []
        for z in self.z_coordinates_m:
            for y in self.y_coordinates_m:
                for x in self.x_coordinates_m:
                    nodes.append((float(x), float(y), float(z)))
        self.node_coordinates_m: NDArray[np.float64] = np.asarray(nodes, dtype=float)

        solids: list[tuple[int, ...]] = []
        for k in range(self.nz):
            for j in range(self.ny):
                for i in range(self.nx):
                    solids.append(
                        (
                            self.node_id(i, j, k),
                            self.node_id(i + 1, j, k),
                            self.node_id(i + 1, j + 1, k),
                            self.node_id(i, j + 1, k),
                            self.node_id(i, j, k + 1),
                            self.node_id(i + 1, j, k + 1),
                            self.node_id(i + 1, j + 1, k + 1),
                            self.node_id(i, j + 1, k + 1),
                        )
                    )
        self.solid_connectivity = tuple(solids)
        self.top_quads = tuple(self._make_top_quads())
        self.exterior_quads = tuple(self._make_exterior_quads())

    def node_id(self, i: int, j: int, k: int) -> int:
        return 1 + i + (self.nx + 1) * (j + (self.ny + 1) * k)

    @property
    def node_count(self) -> int:
        return self.node_coordinates_m.shape[0]

    @property
    def element_count(self) -> int:
        return len(self.solid_connectivity)

    @property
    def volume_m3(self) -> float:
        return self.length_x_m * self.length_y_m * self.length_z_m

    @property
    def element_volume_m3(self) -> float:
        """Minimum element volume (uniform meshes have one unique volume)."""
        return self.dx_m * self.dy_m * self.dz_m

    @property
    def top_z_m(self) -> float:
        return float(self.z_coordinates_m[-1])

    def nearest_node_id(self, point_m: tuple[float, float, float]) -> int:
        point = np.asarray(point_m, dtype=float)
        distance_squared = np.sum((self.node_coordinates_m - point) ** 2, axis=1)
        return int(np.argmin(distance_squared)) + 1

    def nodal_volume_weights_m3(self) -> NDArray[np.float64]:
        weights = np.zeros(self.node_count, dtype=float)
        element_index = 0
        for dz in self.element_widths_z_m:
            for dy in self.element_widths_y_m:
                for dx in self.element_widths_x_m:
                    contribution = float(dx * dy * dz) / 8.0
                    connectivity = self.solid_connectivity[element_index]
                    weights[np.asarray(connectivity, dtype=int) - 1] += contribution
                    element_index += 1
        return weights

    @staticmethod
    def _cell_index(axis: NDArray[np.float64], coordinate: float) -> int:
        if coordinate < axis[0] or coordinate > axis[-1]:
            raise ValueError("interpolation point lies outside mesh")
        return min(max(int(np.searchsorted(axis, coordinate, side="right") - 1), 0), axis.size - 2)

    def local_element_size_m(self, point_m: tuple[float, float, float]) -> tuple[float, float, float]:
        i = self._cell_index(self.x_coordinates_m, point_m[0])
        j = self._cell_index(self.y_coordinates_m, point_m[1])
        k = self._cell_index(self.z_coordinates_m, point_m[2])
        return (
            float(self.element_widths_x_m[i]),
            float(self.element_widths_y_m[j]),
            float(self.element_widths_z_m[k]),
        )

    def interpolate_nodal_field(
        self, values: NDArray[np.float64], point_m: tuple[float, float, float]
    ) -> float:
        """Trilinearly interpolate one nodal field at a physical coordinate."""
        values = np.asarray(values, dtype=float)
        if values.shape != (self.node_count,):
            raise ValueError("field length must equal node_count")
        i = self._cell_index(self.x_coordinates_m, point_m[0])
        j = self._cell_index(self.y_coordinates_m, point_m[1])
        k = self._cell_index(self.z_coordinates_m, point_m[2])
        x0, x1 = self.x_coordinates_m[i : i + 2]
        y0, y1 = self.y_coordinates_m[j : j + 2]
        z0, z1 = self.z_coordinates_m[k : k + 2]
        fractions = (
            (point_m[0] - x0) / (x1 - x0),
            (point_m[1] - y0) / (y1 - y0),
            (point_m[2] - z0) / (z1 - z0),
        )
        result = 0.0
        for dk in (0, 1):
            for dj in (0, 1):
                for di in (0, 1):
                    wx = fractions[0] if di else 1.0 - fractions[0]
                    wy = fractions[1] if dj else 1.0 - fractions[1]
                    wz = fractions[2] if dk else 1.0 - fractions[2]
                    result += wx * wy * wz * values[self.node_id(i + di, j + dj, k + dk) - 1]
        return float(result)

    def mesh_summary(self) -> dict[str, object]:
        return {
            "topology": "structured orthogonal hexahedral",
            "element_type": "SOLID278",
            "nx": self.nx,
            "ny": self.ny,
            "nz": self.nz,
            "node_count": self.node_count,
            "solid_element_count": self.element_count,
            "top_surface_element_count": len(self.top_quads),
            "exterior_surface_element_count": len(self.exterior_quads),
            "element_size_m": [self.dx_m, self.dy_m, self.dz_m],
            "element_size_min_m": [
                float(np.min(self.element_widths_x_m)),
                float(np.min(self.element_widths_y_m)),
                float(np.min(self.element_widths_z_m)),
            ],
            "element_size_max_m": [
                float(np.max(self.element_widths_x_m)),
                float(np.max(self.element_widths_y_m)),
                float(np.max(self.element_widths_z_m)),
            ],
            "element_volume_min_m3": self.element_volume_m3,
            "element_volume_max_m3": float(
                np.max(self.element_widths_x_m)
                * np.max(self.element_widths_y_m)
                * np.max(self.element_widths_z_m)
            ),
            "model_volume_m3": self.volume_m3,
            "aspect_ratio_max_over_min": max(
                np.max(self.element_widths_x_m),
                np.max(self.element_widths_y_m),
                np.max(self.element_widths_z_m),
            )
            / min(
                np.min(self.element_widths_x_m),
                np.min(self.element_widths_y_m),
                np.min(self.element_widths_z_m),
            ),
        }

    def _quad(self, node_ids: tuple[int, int, int, int], boundary: str) -> SurfaceQuad:
        coordinates = self.node_coordinates_m[np.asarray(node_ids) - 1]
        centroid = tuple(float(value) for value in coordinates.mean(axis=0))
        edge_a = coordinates[1] - coordinates[0]
        edge_b = coordinates[3] - coordinates[0]
        area = float(np.linalg.norm(np.cross(edge_a, edge_b)))
        return SurfaceQuad(node_ids, centroid, area, boundary)

    def _make_top_quads(self) -> list[SurfaceQuad]:
        quads: list[SurfaceQuad] = []
        k = self.nz
        for j in range(self.ny):
            for i in range(self.nx):
                quads.append(
                    self._quad(
                        (
                            self.node_id(i, j, k),
                            self.node_id(i + 1, j, k),
                            self.node_id(i + 1, j + 1, k),
                            self.node_id(i, j + 1, k),
                        ),
                        "top",
                    )
                )
        return quads

    def _make_exterior_quads(self) -> list[SurfaceQuad]:
        quads = list(self.top_quads)
        for j in range(self.ny):
            for i in range(self.nx):
                quads.append(
                    self._quad(
                        (
                            self.node_id(i, j + 1, 0),
                            self.node_id(i + 1, j + 1, 0),
                            self.node_id(i + 1, j, 0),
                            self.node_id(i, j, 0),
                        ),
                        "bottom",
                    )
                )
        for k in range(self.nz):
            for j in range(self.ny):
                quads.append(
                    self._quad(
                        (
                            self.node_id(0, j, k),
                            self.node_id(0, j + 1, k),
                            self.node_id(0, j + 1, k + 1),
                            self.node_id(0, j, k + 1),
                        ),
                        "x_min",
                    )
                )
                quads.append(
                    self._quad(
                        (
                            self.node_id(self.nx, j + 1, k),
                            self.node_id(self.nx, j, k),
                            self.node_id(self.nx, j, k + 1),
                            self.node_id(self.nx, j + 1, k + 1),
                        ),
                        "x_max",
                    )
                )
        for k in range(self.nz):
            for i in range(self.nx):
                quads.append(
                    self._quad(
                        (
                            self.node_id(i + 1, 0, k),
                            self.node_id(i, 0, k),
                            self.node_id(i, 0, k + 1),
                            self.node_id(i + 1, 0, k + 1),
                        ),
                        "y_min",
                    )
                )
                quads.append(
                    self._quad(
                        (
                            self.node_id(i, self.ny, k),
                            self.node_id(i + 1, self.ny, k),
                            self.node_id(i + 1, self.ny, k + 1),
                            self.node_id(i, self.ny, k + 1),
                        ),
                        "y_max",
                    )
                )
        return quads
