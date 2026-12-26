"""TOML loader for structural material records."""

from __future__ import annotations

import tomllib
from pathlib import Path

from .structural_schema import (
    StructuralMaterialDefinition,
    StructuralProperty,
    StructuralProvenanceClass,
    ThermalExpansionDefinition,
)


def load_structural_material(path: Path) -> StructuralMaterialDefinition:
    with path.open("rb") as stream:
        raw = tomllib.load(stream)
    if raw.get("schema_version") != 1:
        raise ValueError("unsupported structural material schema version")
    props = raw["properties"]

    def scalar(name: str) -> StructuralProperty:
        item = props[name]
        return StructuralProperty(
            name=name,
            value_SI=float(item["value_SI"]),
            unit_SI=item["unit_SI"],
            provenance=StructuralProvenanceClass(item["provenance"]),
            source=item["source"],
            temperatures_K=tuple(float(value) for value in item.get("temperatures_K", ())),
            temperature_values_SI=tuple(float(value) for value in item.get("temperature_values_SI", ())),
            interpolation=item.get("interpolation", "linear"),
        )

    expansion = props["thermal_expansion"]
    material = StructuralMaterialDefinition(
        material_id=raw["material_id"],
        name=raw["name"],
        symmetry=raw["symmetry"],
        youngs_modulus=scalar("youngs_modulus"),
        poissons_ratio=scalar("poissons_ratio"),
        thermal_expansion=ThermalExpansionDefinition(
            coefficient_per_K=float(expansion["coefficient_per_K"]),
            reference_temperature_K=float(expansion["reference_temperature_K"]),
            coefficient_type=expansion["coefficient_type"],
            provenance=StructuralProvenanceClass(expansion["provenance"]),
            source=expansion["source"],
            temperatures_K=tuple(float(value) for value in expansion.get("temperatures_K", ())),
            coefficients_per_K=tuple(float(value) for value in expansion.get("coefficients_per_K", ())),
            interpolation=expansion.get("interpolation", "linear"),
        ),
        notes=raw.get("notes", ""),
    )
    material.validate()
    return material
