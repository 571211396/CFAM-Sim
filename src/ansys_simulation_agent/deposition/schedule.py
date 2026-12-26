"""Coordinate-driven, irreversible thermal deposition schedules."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Sequence

import numpy as np

from ansys_simulation_agent.orientation import element_centroids


class BirthTemperaturePolicy(StrEnum):
    AMBIENT = "AMBIENT"
    PREHEATED = "PREHEATED"
    EXPLICIT_VALUE = "EXPLICIT_VALUE"
    EXTRUSION_TEMPERATURE = "EXTRUSION_TEMPERATURE"
    TOOLPATH_DEPENDENT = "TOOLPATH_DEPENDENT"


class ActivationState(StrEnum):
    FUTURE_MATERIAL = "FUTURE_MATERIAL"
    ACTIVE_DEPOSITED = "ACTIVE_DEPOSITED"


@dataclass(frozen=True)
class BirthTemperature:
    policy: BirthTemperaturePolicy
    value_K: float | None

    def resolve(self, *, ambient_temperature_K: float | None = None,
                preheat_temperature_K: float | None = None) -> float:
        if self.policy is BirthTemperaturePolicy.AMBIENT:
            value = ambient_temperature_K
        elif self.policy is BirthTemperaturePolicy.PREHEATED:
            value = preheat_temperature_K
        elif self.policy is BirthTemperaturePolicy.EXPLICIT_VALUE:
            value = self.value_K
        else:
            raise ValueError(f"birth policy {self.policy} is reserved for a future phase")
        if value is None or not np.isfinite(value) or value <= 0.0:
            raise ValueError("birth temperature must be explicitly resolvable in kelvin")
        return float(value)


@dataclass(frozen=True)
class DepositionTrack:
    track_id: str
    layer_id: str
    points_m: tuple[tuple[float, float, float], ...]
    speed_m_s: float
    start_time_s: float
    element_ids: tuple[int, ...]
    birth_temperature: BirthTemperature

    def validate(self) -> None:
        points = np.asarray(self.points_m, dtype=float)
        if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] != 3:
            raise ValueError("deposition track requires at least two 3-D points")
        if not np.all(np.isfinite(points)) or np.any(np.linalg.norm(np.diff(points, axis=0), axis=1) <= 0.0):
            raise ValueError("deposition track has invalid geometry")
        if self.speed_m_s <= 0.0 or self.start_time_s < 0.0:
            raise ValueError("deposition speed must be positive and start time nonnegative")
        if not self.element_ids or len(set(self.element_ids)) != len(self.element_ids):
            raise ValueError("track element IDs must be nonempty and unique")

    @property
    def length_m(self) -> float:
        points = np.asarray(self.points_m, dtype=float)
        return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))

    @property
    def end_time_s(self) -> float:
        return self.start_time_s + self.length_m / self.speed_m_s

    def position_at_time(self, time_s: float) -> tuple[float, float, float]:
        self.validate()
        points = np.asarray(self.points_m, dtype=float)
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        distance = np.clip((time_s - self.start_time_s) * self.speed_m_s, 0.0, lengths.sum())
        cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
        segment = min(int(np.searchsorted(cumulative, distance, side="right") - 1), lengths.size - 1)
        fraction = (distance - cumulative[segment]) / lengths[segment]
        value = points[segment] + fraction * (points[segment + 1] - points[segment])
        return tuple(map(float, value))


@dataclass(frozen=True)
class ElementActivation:
    element_id: int
    centroid_x_m: float
    centroid_y_m: float
    centroid_z_m: float
    track_id: str
    layer_id: str
    nearest_toolpath_segment: int
    toolpath_coordinate_m: float
    distance_to_toolpath_m: float
    birth_time_s: float
    birth_temperature_K: float
    activation_criterion: str = "ELEMENT_CENTROID"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _project_to_polyline(point: np.ndarray, points: np.ndarray) -> tuple[int, float, float]:
    vectors = np.diff(points, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    fractions = np.clip(np.einsum("ij,ij->i", point - points[:-1], vectors) / lengths**2, 0.0, 1.0)
    projections = points[:-1] + fractions[:, None] * vectors
    distances = np.linalg.norm(point - projections, axis=1)
    segment = int(np.argmin(distances))
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    coordinate = float(cumulative[segment] + fractions[segment] * lengths[segment])
    return segment, coordinate, float(distances[segment])


@dataclass(frozen=True)
class DepositionSchedule:
    records: tuple[ElementActivation, ...]

    @classmethod
    def from_tracks(cls, mesh, tracks: Sequence[DepositionTrack], *,
                    ambient_temperature_K: float | None = None,
                    preheat_temperature_K: float | None = None) -> "DepositionSchedule":
        centroids = element_centroids(mesh.node_coordinates_m, mesh.solid_connectivity)
        seen: set[int] = set()
        records: list[ElementActivation] = []
        for track in tracks:
            track.validate()
            points = np.asarray(track.points_m, dtype=float)
            birth_temperature = track.birth_temperature.resolve(
                ambient_temperature_K=ambient_temperature_K,
                preheat_temperature_K=preheat_temperature_K,
            )
            for element_id in track.element_ids:
                if element_id < 1 or element_id > mesh.element_count or element_id in seen:
                    raise ValueError("track element IDs must be valid and globally unique")
                seen.add(element_id)
                centroid = centroids[element_id - 1]
                segment, coordinate, distance = _project_to_polyline(centroid, points)
                records.append(ElementActivation(
                    element_id=element_id,
                    centroid_x_m=float(centroid[0]), centroid_y_m=float(centroid[1]),
                    centroid_z_m=float(centroid[2]), track_id=track.track_id,
                    layer_id=track.layer_id, nearest_toolpath_segment=segment,
                    toolpath_coordinate_m=coordinate, distance_to_toolpath_m=distance,
                    birth_time_s=track.start_time_s + coordinate / track.speed_m_s,
                    birth_temperature_K=birth_temperature,
                ))
        records.sort(key=lambda item: (item.birth_time_s, item.track_id, item.toolpath_coordinate_m,
                                       item.element_id))
        return cls(tuple(records))

    @property
    def future_element_ids(self) -> tuple[int, ...]:
        return tuple(record.element_id for record in self.records)

    def active_deposited_ids(self, time_s: float, *, tolerance_s: float = 1.0e-12) -> tuple[int, ...]:
        return tuple(record.element_id for record in self.records
                     if record.birth_time_s <= time_s + tolerance_s)

    def newly_activated_ids(self, previous_time_s: float, time_s: float,
                            *, tolerance_s: float = 1.0e-12) -> tuple[int, ...]:
        if time_s + tolerance_s < previous_time_s:
            raise ValueError("activation time cannot move backward")
        return tuple(record.element_id for record in self.records
                     if previous_time_s + tolerance_s < record.birth_time_s <= time_s + tolerance_s)

    def state(self, element_id: int, time_s: float) -> ActivationState:
        record = next((item for item in self.records if item.element_id == element_id), None)
        if record is None:
            raise KeyError(element_id)
        return (ActivationState.ACTIVE_DEPOSITED
                if record.birth_time_s <= time_s + 1.0e-12 else ActivationState.FUTURE_MATERIAL)


def initialize_newborn_node_temperatures(mesh, previous_temperatures_K, previous_active_ids,
                                          newly_active_ids, birth_temperature_by_element):
    """Set only nodes exclusive to newborn material; shared active-interface nodes stay continuous."""
    temperatures = np.asarray(previous_temperatures_K, dtype=float).copy()
    previous_nodes = {node for eid in previous_active_ids for node in mesh.solid_connectivity[eid - 1]}
    for element_id in newly_active_ids:
        birth_temperature = float(birth_temperature_by_element[element_id])
        if not np.isfinite(birth_temperature) or birth_temperature <= 0.0:
            raise ValueError("invalid explicit birth temperature")
        for node in mesh.solid_connectivity[element_id - 1]:
            if node not in previous_nodes:
                temperatures[node - 1] = birth_temperature
    return temperatures
