"""Coordinate-driven local substrate plus raised-track thermal topology."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .thermal_block import SurfaceQuad


class SteppedTrackDomain:
    """Hex mesh for a substrate and one raised rectangular track.

    Cell activation is determined from physical coordinates. Generated IDs are
    runtime handles only and never define geometry or loads.
    """

    def __init__(
        self,
        x_coordinates_m: ArrayLike,
        y_coordinates_m: ArrayLike,
        z_coordinates_m: ArrayLike,
        *,
        substrate_top_z_m: float,
        track_y_min_m: float,
        track_y_max_m: float,
        track_top_z_m: float,
    ) -> None:
        self.x_coordinates_m = np.asarray(x_coordinates_m, dtype=float)
        self.y_coordinates_m = np.asarray(y_coordinates_m, dtype=float)
        self.z_coordinates_m = np.asarray(z_coordinates_m, dtype=float)
        for axis in (self.x_coordinates_m, self.y_coordinates_m, self.z_coordinates_m):
            if axis.ndim != 1 or axis.size < 2 or np.any(np.diff(axis) <= 0.0):
                raise ValueError("coordinate axes must be finite and strictly increasing")
        if not np.all(np.isfinite(np.concatenate((
            self.x_coordinates_m, self.y_coordinates_m, self.z_coordinates_m
        )))):
            raise ValueError("coordinate axes must be finite")
        if not (track_y_min_m < track_y_max_m):
            raise ValueError("track y bounds are invalid")
        if not (self.z_coordinates_m[0] < substrate_top_z_m < track_top_z_m):
            raise ValueError("substrate/track z bounds are invalid")
        required = (substrate_top_z_m, track_y_min_m, track_y_max_m, track_top_z_m)
        axes = (
            self.z_coordinates_m, self.y_coordinates_m, self.y_coordinates_m,
            self.z_coordinates_m,
        )
        if any(not np.any(np.isclose(axis, value, atol=1e-15, rtol=0.0)) for axis, value in zip(axes, required)):
            raise ValueError("all physical material boundaries must be coordinate planes")

        self.nx = self.x_coordinates_m.size - 1
        self.ny = self.y_coordinates_m.size - 1
        self.nz = self.z_coordinates_m.size - 1
        self.length_x_m = float(np.ptp(self.x_coordinates_m))
        self.length_y_m = float(np.ptp(self.y_coordinates_m))
        self.length_z_m = float(np.ptp(self.z_coordinates_m))
        self.top_z_m = float(track_top_z_m)
        self.element_widths_x_m = np.diff(self.x_coordinates_m)
        self.element_widths_y_m = np.diff(self.y_coordinates_m)
        self.element_widths_z_m = np.diff(self.z_coordinates_m)
        self.dx_m = float(np.min(self.element_widths_x_m))
        self.dy_m = float(np.min(self.element_widths_y_m))
        self.dz_m = float(np.min(self.element_widths_z_m))

        active: set[tuple[int, int, int]] = set()
        for k in range(self.nz):
            z_mid = 0.5 * (self.z_coordinates_m[k] + self.z_coordinates_m[k + 1])
            for j in range(self.ny):
                y_mid = 0.5 * (self.y_coordinates_m[j] + self.y_coordinates_m[j + 1])
                for i in range(self.nx):
                    in_substrate = z_mid < substrate_top_z_m
                    in_track = (
                        substrate_top_z_m < z_mid < track_top_z_m
                        and track_y_min_m < y_mid < track_y_max_m
                    )
                    if in_substrate or in_track:
                        active.add((i, j, k))
        if not active:
            raise ValueError("stepped domain has no active cells")
        self._active_cells = active

        used_nodes = {
            (i + di, j + dj, k + dk)
            for i, j, k in active
            for di in (0, 1)
            for dj in (0, 1)
            for dk in (0, 1)
        }
        ordered_nodes = sorted(used_nodes, key=lambda index: (index[2], index[1], index[0]))
        self._node_ids = {index: number for number, index in enumerate(ordered_nodes, start=1)}
        self.node_coordinates_m = np.asarray(
            [
                (self.x_coordinates_m[i], self.y_coordinates_m[j], self.z_coordinates_m[k])
                for i, j, k in ordered_nodes
            ],
            dtype=float,
        )
        self._cell_order = sorted(active, key=lambda index: (index[2], index[1], index[0]))
        self.solid_connectivity = tuple(self._connectivity(*cell) for cell in self._cell_order)
        self.top_quads, self.exterior_quads = self._make_surfaces()

    def _nid(self, i: int, j: int, k: int) -> int:
        return self._node_ids[(i, j, k)]

    def _connectivity(self, i: int, j: int, k: int) -> tuple[int, ...]:
        return (
            self._nid(i, j, k), self._nid(i + 1, j, k),
            self._nid(i + 1, j + 1, k), self._nid(i, j + 1, k),
            self._nid(i, j, k + 1), self._nid(i + 1, j, k + 1),
            self._nid(i + 1, j + 1, k + 1), self._nid(i, j + 1, k + 1),
        )

    def _quad(self, nodes: tuple[int, int, int, int], boundary: str) -> SurfaceQuad:
        coordinates = self.node_coordinates_m[np.asarray(nodes) - 1]
        area = float(np.linalg.norm(np.cross(coordinates[1] - coordinates[0], coordinates[3] - coordinates[0])))
        return SurfaceQuad(
            node_ids=nodes,
            centroid_m=tuple(float(value) for value in coordinates.mean(axis=0)),
            area_m2=area,
            boundary=boundary,
        )

    def _make_surfaces(self) -> tuple[tuple[SurfaceQuad, ...], tuple[SurfaceQuad, ...]]:
        top: list[SurfaceQuad] = []
        exterior: list[SurfaceQuad] = []
        face_specs = (
            ((-1, 0, 0), lambda i,j,k: (self._nid(i,j,k), self._nid(i,j+1,k), self._nid(i,j+1,k+1), self._nid(i,j,k+1)), "x_min"),
            ((1, 0, 0), lambda i,j,k: (self._nid(i+1,j+1,k), self._nid(i+1,j,k), self._nid(i+1,j,k+1), self._nid(i+1,j+1,k+1)), "x_max"),
            ((0, -1, 0), lambda i,j,k: (self._nid(i+1,j,k), self._nid(i,j,k), self._nid(i,j,k+1), self._nid(i+1,j,k+1)), "y_min"),
            ((0, 1, 0), lambda i,j,k: (self._nid(i,j+1,k), self._nid(i+1,j+1,k), self._nid(i+1,j+1,k+1), self._nid(i,j+1,k+1)), "y_max"),
            ((0, 0, -1), lambda i,j,k: (self._nid(i,j+1,k), self._nid(i+1,j+1,k), self._nid(i+1,j,k), self._nid(i,j,k)), "bottom"),
            ((0, 0, 1), lambda i,j,k: (self._nid(i,j,k+1), self._nid(i+1,j,k+1), self._nid(i+1,j+1,k+1), self._nid(i,j+1,k+1)), "top"),
        )
        for i, j, k in self._cell_order:
            for (di, dj, dk), nodes_fn, outer_name in face_specs:
                neighbor = (i + di, j + dj, k + dk)
                if neighbor in self._active_cells:
                    continue
                boundary = outer_name
                if outer_name in {"y_min", "y_max"} and 0 < j + (dj > 0) < self.ny:
                    boundary = "track_side"
                quad = self._quad(nodes_fn(i, j, k), boundary)
                exterior.append(quad)
                if outer_name == "top":
                    top.append(quad)
        return tuple(top), tuple(exterior)

    @property
    def node_count(self) -> int:
        return self.node_coordinates_m.shape[0]

    @property
    def element_count(self) -> int:
        return len(self.solid_connectivity)

    @property
    def volume_m3(self) -> float:
        return float(sum(
            self.element_widths_x_m[i] * self.element_widths_y_m[j] * self.element_widths_z_m[k]
            for i, j, k in self._cell_order
        ))

    def nodal_volume_weights_m3(self) -> np.ndarray:
        weights = np.zeros(self.node_count, dtype=float)
        for cell, connectivity in zip(self._cell_order, self.solid_connectivity, strict=True):
            i, j, k = cell
            volume = self.element_widths_x_m[i] * self.element_widths_y_m[j] * self.element_widths_z_m[k]
            weights[np.asarray(connectivity) - 1] += volume / 8.0
        return weights

    def nearest_node_id(self, point_m: tuple[float, float, float]) -> int:
        point = np.asarray(point_m, dtype=float)
        return int(np.argmin(np.sum((self.node_coordinates_m - point) ** 2, axis=1))) + 1

    def mesh_summary(self) -> dict[str, object]:
        return {
            "topology": "coordinate-driven stepped substrate plus raised track",
            "element_type": "SOLID278",
            "node_count": self.node_count,
            "solid_element_count": self.element_count,
            "laser_top_surface_element_count": len(self.top_quads),
            "exterior_surface_element_count": len(self.exterior_quads),
            "element_size_min_m": [self.dx_m, self.dy_m, self.dz_m],
            "element_size_max_m": [
                float(np.max(self.element_widths_x_m)),
                float(np.max(self.element_widths_y_m)),
                float(np.max(self.element_widths_z_m)),
            ],
            "model_volume_m3": self.volume_m3,
            "boundary_face_counts": {
                name: sum(face.boundary == name for face in self.exterior_quads)
                for name in sorted({face.boundary for face in self.exterior_quads})
            },
        }
