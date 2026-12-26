"""Independent centroid-to-fiber-path orientation solver."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class PolylinePath:
    points_m: tuple[tuple[float, float, float], ...]
    path_kind: str = "polyline"

    def validate(self) -> None:
        points = np.asarray(self.points_m, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] < 2:
            raise ValueError("a path requires at least two 3-D points")
        if not np.all(np.isfinite(points)):
            raise ValueError("path contains non-finite coordinates")
        if np.any(np.linalg.norm(np.diff(points, axis=0), axis=1) <= 0.0):
            raise ValueError("path contains a zero-length segment")
        if self.path_kind not in {"straight", "polyline", "sampled_spline", "sampled_curve"}:
            raise ValueError("unsupported path kind")


@dataclass(frozen=True)
class FiberOrientation:
    element_id: int
    centroid_m: tuple[float, float, float]
    nearest_segment: int
    nearest_point_m: tuple[float, float, float]
    distance_to_path_m: float
    tangent: tuple[float, float, float]
    axis1: tuple[float, float, float]
    axis2: tuple[float, float, float]
    axis3: tuple[float, float, float]
    orthogonality_error: float
    determinant: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @property
    def rotation_matrix(self) -> NDArray[np.float64]:
        return np.column_stack((self.axis1, self.axis2, self.axis3))


@dataclass(frozen=True)
class FiberOrientationAssignment:
    path_kind: str
    records: tuple[FiberOrientation, ...]

    @property
    def maximum_orthogonality_error(self) -> float:
        return max((item.orthogonality_error for item in self.records), default=0.0)


class FiberPathOrientation:
    """Assign axis 1 from a directed path tangent at every element centroid.

    The algorithm is independent of MAPDL. Straight paths are represented by two
    points, polylines by any number of points, and splines/curves by deterministic
    sampled points supplied by a future geometry adapter.
    """

    def __init__(self, path: PolylinePath) -> None:
        path.validate()
        self.path = path

    def assign(
        self,
        element_ids: NDArray[np.int64] | list[int],
        centroids_m: NDArray[np.float64] | list[tuple[float, float, float]],
    ) -> FiberOrientationAssignment:
        ids = np.asarray(element_ids, dtype=np.int64)
        centroids = np.asarray(centroids_m, dtype=float)
        if centroids.shape != (ids.size, 3) or len(set(map(int, ids))) != ids.size:
            raise ValueError("element IDs and unique 3-D centroids must align")
        points = np.asarray(self.path.points_m, dtype=float)
        starts, vectors = points[:-1], np.diff(points, axis=0)
        lengths2 = np.einsum("ij,ij->i", vectors, vectors)
        records = []
        for element_id, centroid in zip(ids, centroids, strict=True):
            fractions = np.clip(
                np.einsum("ij,ij->i", centroid - starts, vectors) / lengths2, 0.0, 1.0
            )
            projections = starts + fractions[:, None] * vectors
            distances2 = np.einsum("ij,ij->i", centroid - projections, centroid - projections)
            segment = int(np.argmin(distances2))
            axis1 = vectors[segment] / np.sqrt(lengths2[segment])
            candidates = np.asarray(((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)))
            reference = candidates[int(np.argmin(np.abs(candidates @ axis1)))]
            axis2 = np.cross(reference, axis1)
            axis2 /= np.linalg.norm(axis2)
            axis3 = np.cross(axis1, axis2)
            axis3 /= np.linalg.norm(axis3)
            rotation = np.column_stack((axis1, axis2, axis3))
            error = float(np.max(np.abs(rotation.T @ rotation - np.eye(3))))
            records.append(FiberOrientation(
                element_id=int(element_id), centroid_m=tuple(map(float, centroid)),
                nearest_segment=segment,
                nearest_point_m=tuple(map(float, projections[segment])),
                distance_to_path_m=float(np.sqrt(distances2[segment])),
                tangent=tuple(map(float, axis1)), axis1=tuple(map(float, axis1)),
                axis2=tuple(map(float, axis2)), axis3=tuple(map(float, axis3)),
                orthogonality_error=error, determinant=float(np.linalg.det(rotation)),
            ))
        return FiberOrientationAssignment(self.path.path_kind, tuple(records))


def element_centroids(node_coordinates_m: NDArray[np.float64], connectivity) -> NDArray[np.float64]:
    coordinates = np.asarray(node_coordinates_m, dtype=float)
    return np.asarray([coordinates[np.asarray(nodes, dtype=int) - 1].mean(axis=0)
                       for nodes in connectivity], dtype=float)


def local_rotation_matrix(thxy_degrees: float, thyz_degrees: float, thzx_degrees: float) -> np.ndarray:
    """Reconstruct the documented intrinsic LOCAL Z-X-Y rotation sequence."""
    a, b, c = np.deg2rad([thxy_degrees, thyz_degrees, thzx_degrees])
    rz = np.asarray([[np.cos(a), -np.sin(a), 0.0],
                     [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    rx = np.asarray([[1.0, 0.0, 0.0], [0.0, np.cos(b), -np.sin(b)],
                     [0.0, np.sin(b), np.cos(b)]])
    ry = np.asarray([[np.cos(c), 0.0, np.sin(c)], [0.0, 1.0, 0.0],
                     [-np.sin(c), 0.0, np.cos(c)]])
    return rz @ rx @ ry


def local_euler_angles_degrees(rotation: NDArray[np.float64]) -> tuple[float, float, float]:
    """Extract MAPDL LOCAL intrinsic Z-X-Y angles from a right-handed triad."""
    matrix = np.asarray(rotation, dtype=float)
    if matrix.shape != (3, 3) or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-10):
        raise ValueError("rotation must be a 3x3 orthonormal matrix")
    if np.linalg.det(matrix) <= 0.0:
        raise ValueError("rotation must be right handed")
    b = np.arcsin(np.clip(matrix[2, 1], -1.0, 1.0))
    if abs(np.cos(b)) < 1.0e-10:
        raise ValueError("LOCAL Euler extraction is singular for this triad")
    a = np.arctan2(-matrix[0, 1], matrix[1, 1])
    c = np.arctan2(-matrix[2, 0], matrix[2, 2])
    return tuple(map(float, np.rad2deg([a, b, c])))
