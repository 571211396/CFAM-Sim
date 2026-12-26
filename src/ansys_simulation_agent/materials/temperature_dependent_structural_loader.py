"""Loader for Phase 4B temperature-dependent structural materials."""

from __future__ import annotations

import tomllib
from pathlib import Path

from .structural_schema import StructuralProvenanceClass
from .temperature_dependent_structural import (
    CTEDefinitionType,
    StructuralPropertyTable,
    TemperatureDependentStructuralMaterial,
)


def load_temperature_dependent_structural_material(path: Path) -> TemperatureDependentStructuralMaterial:
    with path.open("rb") as stream:
        raw = tomllib.load(stream)
    if raw.get("schema_version") != 2:
        raise ValueError("temperature-dependent structural material requires schema_version=2")

    def table(name: str) -> StructuralPropertyTable:
        item = raw["properties"][name]
        return StructuralPropertyTable(
            name=name,
            temperatures_K=tuple(float(value) for value in item["temperature_K"]),
            values_SI=tuple(float(value) for value in item["values_SI"]),
            unit_SI=item["unit_SI"],
            provenance=StructuralProvenanceClass(item["provenance"]),
            original_source=item["original_source"],
            uncertainty=item.get("uncertainty"),
            interpolation=item.get("interpolation", "linear"),
        )

    expansion = raw["thermal_expansion"]
    material = TemperatureDependentStructuralMaterial(
        material_id=raw["material_id"],
        name=raw["name"],
        youngs_modulus=table("youngs_modulus"),
        poissons_ratio=table("poissons_ratio"),
        thermal_expansion=table("thermal_expansion"),
        cte_definition_type=CTEDefinitionType(expansion["type"]),
        reference_temperature_K=float(expansion["reference_temperature_K"]),
        cte_definition_temperature_K=float(expansion["definition_temperature_K"]),
        provenance=StructuralProvenanceClass(raw["provenance"]),
        source_status=raw["source_status"],
        notes=raw.get("notes", ""),
    )
    material.validate()
    return material
