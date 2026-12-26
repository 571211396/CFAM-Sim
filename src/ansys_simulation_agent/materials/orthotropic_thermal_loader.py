"""TOML loader for the dedicated Phase 4C-T thermal material schema."""

from __future__ import annotations

import tomllib
from pathlib import Path

from .orthotropic_thermal import (
    DirectionalThermalProperty,
    OrthotropicThermalMaterial,
    ThermalMaterialSymmetry,
    ThermalPropertyProvenance,
)


def load_orthotropic_thermal_material(path: Path) -> OrthotropicThermalMaterial:
    with path.open("rb") as stream:
        raw = tomllib.load(stream)
    if raw.get("schema_version") != 1:
        raise ValueError("unsupported orthotropic thermal material schema version")
    properties = []
    for name in ("k1", "k2", "k3", "rho", "cp"):
        item = raw["properties"][name]
        properties.append(DirectionalThermalProperty(
            name=name,
            temperatures_K=tuple(float(value) for value in item["temperatures_K"]),
            values_SI=tuple(float(value) for value in item["values_SI"]),
            unit_SI=item["unit_SI"],
            valid_min_K=float(item["valid_min_K"]),
            valid_max_K=float(item["valid_max_K"]),
            provenance=ThermalPropertyProvenance(item["provenance"]),
            uncertainty=item["uncertainty"],
            measurement_direction=item["measurement_direction"],
            original_source=item["original_source"],
            interpolation=item.get("interpolation", "linear"),
        ))
    material = OrthotropicThermalMaterial(
        material_id=raw["material_id"],
        name=raw["name"],
        material_type=raw["material_type"],
        symmetry=ThermalMaterialSymmetry(raw["symmetry"]),
        properties=tuple(properties),
        source_status=raw["source_status"],
        notes=raw.get("notes", ""),
    )
    material.validate()
    return material
