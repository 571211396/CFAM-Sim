"""Material validation and explicit temperature-range quality gates."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

from .schema import MaterialDefinition, ProvenanceClass, TabulatedProperty


EXPECTED_UNITS = {
    "rho": "kg/m^3",
    "cp": "J/(kg*K)",
    "kx": "W/(m*K)",
    "ky": "W/(m*K)",
    "kz": "W/(m*K)",
}


class ExtrapolationPolicy(StrEnum):
    FORBID = "FORBID"
    PERMIT_SMALL = "PERMIT_SMALL"


@dataclass(frozen=True)
class RangeAssessment:
    classification: str
    passed: bool
    requested_min_K: float
    requested_max_K: float
    valid_min_K: float
    valid_max_K: float
    undershoot_K: float
    overshoot_K: float
    message: str


def _validate_provenance(prop: TabulatedProperty) -> None:
    provenance = prop.provenance
    kind = provenance.classification
    if kind is ProvenanceClass.MEASURED and not provenance.measurement_method:
        raise ValueError(f"{prop.name}: MEASURED provenance needs measurement_method")
    if kind is ProvenanceClass.MEASURED_LEGACY:
        if provenance.source_status != "measured_legacy":
            raise ValueError(f"{prop.name}: MEASURED_LEGACY needs source_status=measured_legacy")
        if provenance.raw_data_available is not False:
            raise ValueError(f"{prop.name}: legacy raw-data availability must be recorded exactly")
        if provenance.uncertainty_available is not False:
            raise ValueError(f"{prop.name}: legacy uncertainty availability must be recorded exactly")
        if not provenance.legacy_source_sha256:
            raise ValueError(f"{prop.name}: MEASURED_LEGACY needs source file SHA-256")
    if kind is ProvenanceClass.LITERATURE and not (provenance.citation or provenance.doi):
        raise ValueError(f"{prop.name}: LITERATURE provenance needs citation or DOI")
    if kind is ProvenanceClass.CALIBRATED and not (
        provenance.calibration_case_ids and provenance.calibration_objective
    ):
        raise ValueError(f"{prop.name}: CALIBRATED provenance needs case IDs and objective")
    if kind is ProvenanceClass.ASSUMED and not provenance.assumption_reason:
        raise ValueError(f"{prop.name}: ASSUMED provenance needs assumption_reason")


def validate_property(prop: TabulatedProperty) -> None:
    if prop.name not in EXPECTED_UNITS:
        raise ValueError(f"unsupported property name: {prop.name}")
    if prop.unit_SI != EXPECTED_UNITS[prop.name]:
        raise ValueError(f"{prop.name}: expected SI unit {EXPECTED_UNITS[prop.name]}")
    if prop.interpolation != "linear":
        raise ValueError(f"{prop.name}: only explicit linear interpolation is supported")
    if len(prop.temperatures_K) != len(prop.values_SI) or not prop.values_SI:
        raise ValueError(f"{prop.name}: temperature/value counts must match and be nonzero")
    if not all(isfinite(value) for value in (*prop.temperatures_K, *prop.values_SI)):
        raise ValueError(f"{prop.name}: table contains a non-finite value")
    if any(value <= 0.0 for value in prop.values_SI):
        raise ValueError(f"{prop.name}: values must be positive")
    if len(prop.temperatures_K) > 1 and any(
        right <= left
        for left, right in zip(prop.temperatures_K, prop.temperatures_K[1:])
    ):
        raise ValueError(f"{prop.name}: temperatures must be strictly increasing and unique")
    if not isfinite(prop.valid_min_K) or not isfinite(prop.valid_max_K):
        raise ValueError(f"{prop.name}: validity bounds must be finite")
    if prop.valid_min_K >= prop.valid_max_K:
        raise ValueError(f"{prop.name}: invalid temperature range")
    if any(
        temperature < prop.valid_min_K or temperature > prop.valid_max_K
        for temperature in prop.temperatures_K
    ):
        raise ValueError(f"{prop.name}: table point lies outside declared validity")
    _validate_provenance(prop)


def validate_material(material: MaterialDefinition, *, case_status: str | None = None) -> None:
    if material.symmetry not in {"isotropic", "orthotropic"}:
        raise ValueError("material symmetry must be isotropic or orthotropic")
    for prop in material.properties:
        validate_property(prop)
    if material.symmetry == "isotropic" and not (
        material.kx.values_SI == material.ky.values_SI == material.kz.values_SI
        and material.kx.temperatures_K
        == material.ky.temperatures_K
        == material.kz.temperatures_K
    ):
        raise ValueError("isotropic material requires identical kx, ky, and kz tables")
    lower, upper = material.validity_range_K
    if lower >= upper:
        raise ValueError("material properties have no common validity interval")
    if case_status == "PREDICTION" and material.assumed_properties:
        names = ", ".join(material.assumed_properties)
        raise ValueError(f"PREDICTION blocked by ASSUMED material properties: {names}")
    if case_status == "PREDICTION" and any(
        item.provenance.classification is ProvenanceClass.MEASURED_LEGACY
        for item in material.properties
    ):
        raise ValueError("PREDICTION blocked by legacy measurements without raw data/uncertainty")


def assess_temperature_range(
    material: MaterialDefinition,
    requested_min_K: float,
    requested_max_K: float,
    *,
    policy: ExtrapolationPolicy = ExtrapolationPolicy.FORBID,
    max_extrapolation_K: float = 0.0,
) -> RangeAssessment:
    """Classify a preflight envelope or post-solve actual range."""
    validate_material(material)
    if not all(isfinite(value) for value in (requested_min_K, requested_max_K)):
        raise ValueError("requested temperature range must be finite")
    if requested_min_K > requested_max_K:
        raise ValueError("requested minimum exceeds maximum")
    valid_min, valid_max = material.validity_range_K
    undershoot = max(0.0, valid_min - requested_min_K)
    overshoot = max(0.0, requested_max_K - valid_max)
    if undershoot == 0.0 and overshoot == 0.0:
        classification, passed = "PASS", True
        message = "temperature range is inside all property validity intervals"
    elif (
        policy is ExtrapolationPolicy.PERMIT_SMALL
        and max_extrapolation_K > 0.0
        and max(undershoot, overshoot) <= max_extrapolation_K
    ):
        classification, passed = "CLASS_B_REVIEW_REQUIRED", True
        message = "explicit small extrapolation permission used; review required"
    else:
        classification, passed = "CLASS_A_BLOCKING", False
        message = "material property validity range exceeded"
    return RangeAssessment(
        classification=classification,
        passed=passed,
        requested_min_K=requested_min_K,
        requested_max_K=requested_max_K,
        valid_min_K=valid_min,
        valid_max_K=valid_max,
        undershoot_K=undershoot,
        overshoot_K=overshoot,
        message=message,
    )
