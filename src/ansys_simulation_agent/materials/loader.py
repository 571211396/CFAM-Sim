"""TOML loader for traceable material records."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from .schema import MaterialDefinition, PropertyProvenance, ProvenanceClass, TabulatedProperty
from .validation import validate_material


def _property(name: str, raw: dict[str, Any]) -> TabulatedProperty:
    provenance_raw = raw["provenance"]
    provenance = PropertyProvenance(
        classification=ProvenanceClass(provenance_raw["classification"]),
        citation=provenance_raw.get("citation"),
        doi=provenance_raw.get("doi"),
        measurement_method=provenance_raw.get("measurement_method"),
        sample_state=provenance_raw.get("sample_state"),
        calibration_case_ids=tuple(provenance_raw.get("calibration_case_ids", ())),
        calibration_objective=provenance_raw.get("calibration_objective"),
        assumption_reason=provenance_raw.get("assumption_reason"),
        source_status=provenance_raw.get("source_status"),
        raw_data_available=provenance_raw.get("raw_data_available"),
        uncertainty_available=provenance_raw.get("uncertainty_available"),
        legacy_source_sha256=provenance_raw.get("legacy_source_sha256"),
    )
    return TabulatedProperty(
        name=name,
        temperatures_K=tuple(float(value) for value in raw["temperatures_K"]),
        values_SI=tuple(float(value) for value in raw["values_SI"]),
        unit_SI=raw["unit_SI"],
        valid_min_K=float(raw["valid_min_K"]),
        valid_max_K=float(raw["valid_max_K"]),
        provenance=provenance,
        original_unit=raw.get("original_unit"),
        interpolation=raw.get("interpolation", "linear"),
    )


def load_material(path: Path, *, case_status: str | None = None) -> MaterialDefinition:
    with path.open("rb") as stream:
        raw = tomllib.load(stream)
    if raw.get("schema_version") != 1:
        raise ValueError("unsupported material schema version")
    properties = raw["properties"]
    material = MaterialDefinition(
        material_id=raw["material_id"],
        name=raw["name"],
        symmetry=raw["symmetry"],
        rho=_property("rho", properties["rho"]),
        cp=_property("cp", properties["cp"]),
        kx=_property("kx", properties["kx"]),
        ky=_property("ky", properties["ky"]),
        kz=_property("kz", properties["kz"]),
        notes=raw.get("notes", ""),
    )
    validate_material(material, case_status=case_status)
    return material
