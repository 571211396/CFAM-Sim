"""Geometry-derived exposed faces for changing active volume sets."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


# SOLID278 homogeneous face labels for I,J,K,L,M,N,O,P connectivity.
_FACE_LOCAL_NODES = {
    1: (1, 0, 3, 2), 2: (0, 1, 5, 4), 3: (1, 2, 6, 5),
    4: (2, 3, 7, 6), 5: (3, 0, 4, 7), 6: (4, 5, 6, 7),
}


@dataclass(frozen=True)
class ExposedFace:
    element_id: int
    face_number: int
    node_ids: tuple[int, int, int, int]
    centroid_m: tuple[float, float, float]
    normal: tuple[float, float, float]
    area_m2: float

    @property
    def upward(self) -> bool:
        return self.normal[2] > 0.5

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def exposed_faces(mesh, active_element_ids) -> tuple[ExposedFace, ...]:
    active = set(map(int, active_element_ids))
    if any(eid < 1 or eid > mesh.element_count for eid in active):
        raise ValueError("active element ID outside mesh")
    active_face_keys: dict[tuple[int, ...], list[tuple[int, int, tuple[int, ...]]]] = {}
    for element_id in active:
        connectivity = mesh.solid_connectivity[element_id - 1]
        for face_number, local in _FACE_LOCAL_NODES.items():
            nodes = tuple(connectivity[index] for index in local)
            active_face_keys.setdefault(tuple(sorted(nodes)), []).append((element_id, face_number, nodes))
    records: list[ExposedFace] = []
    for occurrences in active_face_keys.values():
        if len(occurrences) != 1:
            continue
        element_id, face_number, nodes = occurrences[0]
        coordinates = mesh.node_coordinates_m[np.asarray(nodes, dtype=int) - 1]
        centroid = coordinates.mean(axis=0)
        normal_vector = np.cross(coordinates[1] - coordinates[0], coordinates[3] - coordinates[0])
        area = float(np.linalg.norm(normal_vector))
        if area <= 0.0:
            raise ValueError("zero-area exposed face")
        normal = normal_vector / area
        element_centroid = mesh.node_coordinates_m[
            np.asarray(mesh.solid_connectivity[element_id - 1], dtype=int) - 1
        ].mean(axis=0)
        if np.dot(normal, centroid - element_centroid) < 0.0:
            normal = -normal
        records.append(ExposedFace(
            element_id, face_number, tuple(map(int, nodes)), tuple(map(float, centroid)),
            tuple(map(float, normal)), area,
        ))
    records.sort(key=lambda item: (item.element_id, item.face_number))
    return tuple(records)


def upward_exposed_faces(mesh, active_element_ids) -> tuple[ExposedFace, ...]:
    return tuple(face for face in exposed_faces(mesh, active_element_ids) if face.upward)
