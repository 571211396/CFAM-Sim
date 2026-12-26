"""TOML loader for the dedicated continuous-fiber orthotropic schema."""

from __future__ import annotations

import tomllib
from pathlib import Path

from .orthotropic_composite import (
    ALL_PROPERTIES,
    CompositeProvenance,
    ContinuousFiberOrthotropicMaterial,
    OrthotropicPropertyTable,
)


def load_orthotropic_composite_material(path: Path) -> ContinuousFiberOrthotropicMaterial:
    with path.open("rb") as stream:
        raw = tomllib.load(stream)
    if raw.get("schema_version") != 1:
        raise ValueError("orthotropic composite material requires schema_version=1")
    properties = raw.get("properties", {})
    tables = []
    for name in ALL_PROPERTIES:
        if name not in properties:
            continue
        item = properties[name]
        tables.append(OrthotropicPropertyTable(
            name=name,
            temperatures_K=tuple(float(value) for value in item["temperature_K"]),
            values_SI=tuple(float(value) for value in item["values_SI"]),
            unit_SI=item["unit_SI"],
            provenance=CompositeProvenance(item["provenance"]),
            original_source=item["original_source"],
            interpolation=item.get("interpolation", "linear"),
            uncertainty=item.get("uncertainty"),
        ))
    material = ContinuousFiberOrthotropicMaterial(
        material_id=raw["material_id"],
        name=raw["name"],
        material_class=raw["material_class"],
        properties=tuple(tables),
        reference_temperature_K=float(raw["thermal_expansion"]["reference_temperature_K"]),
        cte_definition_type=raw["thermal_expansion"]["type"],
        provenance=CompositeProvenance(raw["provenance"]),
        source_status=raw["source_status"],
        future_degree_of_cure=raw["future_fields"]["degree_of_cure"],
        notes=raw.get("notes", ""),
    )
    material.validate()
    return material
