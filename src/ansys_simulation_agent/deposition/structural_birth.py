"""Explicit mechanical reference states for structural deposition."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum

import numpy as np

from .schedule import DepositionSchedule


class StructuralBirthReferencePolicy(StrEnum):
    """Supported stress-free reference-temperature policies."""

    GLOBAL_REFERENCE = "GLOBAL_REFERENCE"
    MATERIAL_REFERENCE = "MATERIAL_REFERENCE"
    BIRTH_TEMPERATURE_REFERENCE = "BIRTH_TEMPERATURE_REFERENCE"
    ELEMENTWISE_REFERENCE_STATE = "ELEMENTWISE_REFERENCE_STATE"


@dataclass(frozen=True)
class StructuralBirthReference:
    element_id: int
    activation_time_s: float
    thermal_birth_temperature_K: float
    mechanical_reference_temperature_K: float
    material_number: int
    policy: StructuralBirthReferencePolicy
    implementation: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def assign_structural_birth_references(
    schedule: DepositionSchedule,
    policy: StructuralBirthReferencePolicy,
    *,
    global_reference_temperature_K: float,
    material_reference_temperature_K: float,
    first_material_number: int = 2,
    grouping_tolerance_K: float = 1.0e-9,
) -> tuple[StructuralBirthReference, ...]:
    """Resolve one visible structural reference state per deposited element.

    ``BIRTH_TEMPERATURE_REFERENCE`` uses duplicated material cards and one
    constant ``MP,REFT`` value per distinct birth-temperature group.  This is
    the documented MAPDL representation that remains compatible with SOLID185
    birth/death.  It is not an elementwise initial-strain approximation.
    """
    if grouping_tolerance_K <= 0.0:
        raise ValueError("grouping_tolerance_K must be positive")
    for value in (global_reference_temperature_K, material_reference_temperature_K):
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError("reference temperatures must be finite positive kelvin values")
    if policy is StructuralBirthReferencePolicy.ELEMENTWISE_REFERENCE_STATE:
        raise NotImplementedError(
            "ELEMENTWISE_REFERENCE_STATE is reserved: Phase 5B does not use INISTATE "
            "as a substitute for an elementwise thermal stress-free reference"
        )

    groups: list[float] = []
    rows: list[StructuralBirthReference] = []
    for record in schedule.records:
        if policy is StructuralBirthReferencePolicy.GLOBAL_REFERENCE:
            reference = float(global_reference_temperature_K)
            material_number = 1
            implementation = "TREF global; no MP,REFT override"
        elif policy is StructuralBirthReferencePolicy.MATERIAL_REFERENCE:
            reference = float(material_reference_temperature_K)
            material_number = 1
            implementation = "single material card with constant MP,REFT"
        else:
            reference = float(record.birth_temperature_K)
            match = next((index for index, value in enumerate(groups)
                          if abs(value - reference) <= grouping_tolerance_K), None)
            if match is None:
                groups.append(reference)
                match = len(groups) - 1
            material_number = first_material_number + match
            implementation = "birth-temperature-group material card with constant MP,REFT"
        rows.append(StructuralBirthReference(
            element_id=record.element_id,
            activation_time_s=record.birth_time_s,
            thermal_birth_temperature_K=record.birth_temperature_K,
            mechanical_reference_temperature_K=reference,
            material_number=material_number,
            policy=policy,
            implementation=implementation,
        ))
    return tuple(rows)


def activation_identity_rows(
    thermal_schedule: DepositionSchedule,
    structural_schedule: DepositionSchedule,
    *,
    configured_offset_s: float = 0.0,
    tolerance_s: float = 1.0e-12,
) -> list[dict[str, object]]:
    """Compare coordinate-driven schedules without relying on ID arithmetic."""
    thermal = {record.element_id: record for record in thermal_schedule.records}
    structural = {record.element_id: record for record in structural_schedule.records}
    rows: list[dict[str, object]] = []
    for element_id in sorted(thermal.keys() | structural.keys()):
        t_item, s_item = thermal.get(element_id), structural.get(element_id)
        mismatch = (float("inf") if t_item is None or s_item is None else
                    abs((s_item.birth_time_s - t_item.birth_time_s) - configured_offset_s))
        rows.append({
            "element_id": element_id,
            "thermal_track_id": None if t_item is None else t_item.track_id,
            "structural_track_id": None if s_item is None else s_item.track_id,
            "thermal_birth_time_s": None if t_item is None else t_item.birth_time_s,
            "structural_birth_time_s": None if s_item is None else s_item.birth_time_s,
            "configured_offset_s": configured_offset_s,
            "absolute_mismatch_s": mismatch,
            "coordinate_driven_identity": bool(
                t_item is not None and s_item is not None
                and t_item.track_id == s_item.track_id
                and t_item.layer_id == s_item.layer_id
                and mismatch <= tolerance_s
            ),
        })
    return rows


def inactive_only_nodes(mesh, active_element_ids, future_element_ids) -> tuple[int, ...]:
    """Nodes supported exclusively by currently killed future elements."""
    active_nodes = {node for eid in active_element_ids for node in mesh.solid_connectivity[eid - 1]}
    future_nodes = {node for eid in future_element_ids for node in mesh.solid_connectivity[eid - 1]}
    return tuple(sorted(future_nodes - active_nodes))
