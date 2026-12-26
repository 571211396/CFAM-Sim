"""Dedicated continuous-fiber orthotropic thermoelastic material model."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np


class CompositeProvenance(StrEnum):
    BENCHMARK = "BENCHMARK"
    MEASURED = "MEASURED"
    LITERATURE = "LITERATURE"
    ASSUMED = "ASSUMED"
    CALIBRATED = "CALIBRATED"
    MISSING = "MISSING"


STRUCTURAL_PROPERTIES = (
    "E1", "E2", "E3", "G12", "G13", "G23", "nu12", "nu13", "nu23",
    "alpha1", "alpha2", "alpha3",
)
THERMAL_PROPERTIES = ("k1", "k2", "k3", "specific_heat", "density")
ALL_PROPERTIES = STRUCTURAL_PROPERTIES + THERMAL_PROPERTIES

UNITS = {
    "E1": "Pa", "E2": "Pa", "E3": "Pa",
    "G12": "Pa", "G13": "Pa", "G23": "Pa",
    "nu12": "1", "nu13": "1", "nu23": "1",
    "alpha1": "1/K", "alpha2": "1/K", "alpha3": "1/K",
    "k1": "W/(m*K)", "k2": "W/(m*K)", "k3": "W/(m*K)",
    "specific_heat": "J/(kg*K)", "density": "kg/m^3",
}

MAPDL_LABELS = {
    "E1": "EX", "E2": "EY", "E3": "EZ",
    "G12": "GXY", "G13": "GXZ", "G23": "GYZ",
    "nu12": "PRXY", "nu13": "PRXZ", "nu23": "PRYZ",
    "alpha1": "ALPX", "alpha2": "ALPY", "alpha3": "ALPZ",
    "k1": "KXX", "k2": "KYY", "k3": "KZZ",
    "specific_heat": "C", "density": "DENS",
}


@dataclass(frozen=True)
class OrthotropicPropertyTable:
    name: str
    temperatures_K: tuple[float, ...]
    values_SI: tuple[float, ...]
    unit_SI: str
    provenance: CompositeProvenance
    original_source: str
    interpolation: str = "linear"
    uncertainty: str | None = None

    def validate(self) -> None:
        if self.name not in ALL_PROPERTIES:
            raise ValueError(f"unsupported orthotropic property: {self.name}")
        temperatures = np.asarray(self.temperatures_K, dtype=float)
        values = np.asarray(self.values_SI, dtype=float)
        if temperatures.ndim != 1 or temperatures.size < 2 or temperatures.size != values.size:
            raise ValueError(f"{self.name} requires equal arrays with at least two points")
        if not np.all(np.isfinite(temperatures)) or np.any(np.diff(temperatures) <= 0.0):
            raise ValueError(f"{self.name} temperatures must be finite and strictly increasing")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{self.name} contains non-finite values")
        if self.unit_SI != UNITS[self.name]:
            raise ValueError(f"{self.name} requires {UNITS[self.name]}, got {self.unit_SI}")
        if self.interpolation != "linear":
            raise ValueError("Phase 4C supports explicit linear interpolation only")
        if not self.original_source.strip():
            raise ValueError(f"{self.name} requires original_source")
        if self.name.startswith(("E", "G", "k")) or self.name in {"specific_heat", "density"}:
            if np.any(values <= 0.0):
                raise ValueError(f"{self.name} values must be positive")

    @property
    def range_K(self) -> tuple[float, float]:
        return self.temperatures_K[0], self.temperatures_K[-1]

    def evaluate(self, temperature_K: float) -> float:
        self.validate()
        low, high = self.range_K
        if temperature_K < low or temperature_K > high:
            raise ValueError(
                f"ORTHOTROPIC_PROPERTY_RANGE_EXCEEDED: {self.name} at {temperature_K} K "
                f"outside [{low}, {high}] K"
            )
        return float(np.interp(temperature_K, self.temperatures_K, self.values_SI))


@dataclass(frozen=True)
class ContinuousFiberOrthotropicMaterial:
    material_id: str
    name: str
    material_class: str
    properties: tuple[OrthotropicPropertyTable, ...]
    reference_temperature_K: float
    cte_definition_type: str
    provenance: CompositeProvenance
    source_status: str
    future_degree_of_cure: str
    notes: str = ""

    @property
    def table_map(self) -> dict[str, OrthotropicPropertyTable]:
        return {table.name: table for table in self.properties}

    @property
    def common_range_K(self) -> tuple[float, float]:
        return (
            max(table.range_K[0] for table in self.properties),
            min(table.range_K[1] for table in self.properties),
        )

    def value(self, name: str, temperature_K: float) -> float:
        return self.table_map[name].evaluate(temperature_K)

    def validate(self) -> None:
        if self.material_class != "CONTINUOUS_FIBER_ORTHOTROPIC":
            raise ValueError("material_class must be CONTINUOUS_FIBER_ORTHOTROPIC")
        if not self.material_id.strip() or not self.name.strip():
            raise ValueError("material_id and name are required")
        names = [table.name for table in self.properties]
        if len(names) != len(set(names)):
            raise ValueError("duplicate orthotropic property")
        missing = sorted(set(ALL_PROPERTIES) - set(names))
        extra = sorted(set(names) - set(ALL_PROPERTIES))
        if missing or extra:
            raise ValueError(f"orthotropic property set mismatch: missing={missing}, extra={extra}")
        for table in self.properties:
            table.validate()
        if self.cte_definition_type not in {"SECANT", "INSTANTANEOUS"}:
            raise ValueError("CTE type must be SECANT or INSTANTANEOUS")
        if self.future_degree_of_cure != "RESERVED_NOT_IMPLEMENTED":
            raise ValueError("degree of cure is reserved but not implemented in Phase 4C")
        low, high = self.common_range_K
        if low > high or not low <= self.reference_temperature_K <= high:
            raise ValueError("reference temperature lies outside common material range")
        knots = sorted({temperature for table in self.properties for temperature in table.temperatures_K
                        if low <= temperature <= high})
        for temperature in knots:
            compliance = compliance_matrix(self, temperature)
            eigenvalues = np.linalg.eigvalsh(compliance)
            if np.min(eigenvalues) <= 0.0:
                raise ValueError(
                    f"orthotropic compliance is not positive definite at {temperature} K"
                )

    def assess_range(self, minimum_K: float, maximum_K: float) -> dict[str, object]:
        details: dict[str, object] = {}
        passed = True
        for table in self.properties:
            low, high = table.range_K
            item_pass = minimum_K >= low and maximum_K <= high
            details[table.name] = {"valid_min_K": low, "valid_max_K": high, "pass": item_pass}
            passed &= item_pass
        return {
            "applied_min_K": minimum_K,
            "applied_max_K": maximum_K,
            "policy": "NO_EXTRAPOLATION",
            "status": "PASS" if passed else "ORTHOTROPIC_PROPERTY_RANGE_EXCEEDED",
            "properties": details,
        }


def compliance_matrix(material: ContinuousFiberOrthotropicMaterial, temperature_K: float) -> np.ndarray:
    """Return engineering compliance in [11,22,33,12,23,13] ordering."""
    values = {name: material.value(name, temperature_K) for name in STRUCTURAL_PROPERTIES}
    matrix = np.zeros((6, 6), dtype=float)
    matrix[0, 0] = 1.0 / values["E1"]
    matrix[1, 1] = 1.0 / values["E2"]
    matrix[2, 2] = 1.0 / values["E3"]
    matrix[0, 1] = matrix[1, 0] = -values["nu12"] / values["E1"]
    matrix[0, 2] = matrix[2, 0] = -values["nu13"] / values["E1"]
    matrix[1, 2] = matrix[2, 1] = -values["nu23"] / values["E2"]
    matrix[3, 3] = 1.0 / values["G12"]
    matrix[4, 4] = 1.0 / values["G23"]
    matrix[5, 5] = 1.0 / values["G13"]
    return matrix


def thermal_strain_material(
    material: ContinuousFiberOrthotropicMaterial, temperature_K: float
) -> np.ndarray:
    if material.cte_definition_type != "SECANT":
        raise NotImplementedError("analytical instantaneous orthotropic CTE integration is not yet used")
    delta = temperature_K - material.reference_temperature_K
    return np.asarray([
        material.value("alpha1", temperature_K) * delta,
        material.value("alpha2", temperature_K) * delta,
        material.value("alpha3", temperature_K) * delta,
        0.0, 0.0, 0.0,
    ])


def stress_vector_to_tensor(values: np.ndarray) -> np.ndarray:
    s11, s22, s33, s12, s23, s13 = np.asarray(values, dtype=float)
    return np.asarray([[s11, s12, s13], [s12, s22, s23], [s13, s23, s33]])


def stress_tensor_to_vector(tensor: np.ndarray) -> np.ndarray:
    tensor = np.asarray(tensor, dtype=float)
    return np.asarray([tensor[0, 0], tensor[1, 1], tensor[2, 2],
                       tensor[0, 1], tensor[1, 2], tensor[0, 2]])


def engineering_strain_to_tensor(values: np.ndarray) -> np.ndarray:
    e11, e22, e33, g12, g23, g13 = np.asarray(values, dtype=float)
    return np.asarray([[e11, g12 / 2.0, g13 / 2.0],
                       [g12 / 2.0, e22, g23 / 2.0],
                       [g13 / 2.0, g23 / 2.0, e33]])


def strain_tensor_to_engineering(tensor: np.ndarray) -> np.ndarray:
    tensor = np.asarray(tensor, dtype=float)
    return np.asarray([tensor[0, 0], tensor[1, 1], tensor[2, 2],
                       2.0 * tensor[0, 1], 2.0 * tensor[1, 2], 2.0 * tensor[0, 2]])


def rotation_about_global_z(angle_degrees: float) -> np.ndarray:
    angle = np.deg2rad(angle_degrees)
    cosine, sine = float(np.cos(angle)), float(np.sin(angle))
    return np.asarray([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def global_strain_under_global_stress(
    material: ContinuousFiberOrthotropicMaterial,
    temperature_K: float,
    material_axes_global: np.ndarray,
    global_stress: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return global engineering strain plus local stress/strain analytical vectors."""
    rotation = np.asarray(material_axes_global, dtype=float)
    stress_global_tensor = stress_vector_to_tensor(global_stress)
    stress_local = stress_tensor_to_vector(rotation.T @ stress_global_tensor @ rotation)
    strain_local = compliance_matrix(material, temperature_K) @ stress_local
    strain_local += thermal_strain_material(material, temperature_K)
    strain_global_tensor = rotation @ engineering_strain_to_tensor(strain_local) @ rotation.T
    return strain_tensor_to_engineering(strain_global_tensor), stress_local, strain_local


def orthotropic_mapdl_commands(
    material: ContinuousFiberOrthotropicMaterial,
    material_number: int = 1,
    *,
    include_structural: bool = True,
    include_thermal: bool = True,
) -> list[str]:
    material.validate()
    selected: list[str] = []
    if include_structural:
        selected.extend(STRUCTURAL_PROPERTIES)
    if include_thermal:
        selected.extend(THERMAL_PROPERTIES)
    commands = [
        f"MP,REFT,{material_number},{material.reference_temperature_K:.16g}",
        f"TREF,{material.reference_temperature_K:.16g}",
    ]
    for name in selected:
        table = material.table_map[name]
        label = MAPDL_LABELS[name]
        if name.startswith("alpha") and material.cte_definition_type == "INSTANTANEOUS":
            label = {"alpha1": "CTEX", "alpha2": "CTEY", "alpha3": "CTEZ"}[name]
        commands.append("MPTEMP")
        for start in range(0, len(table.temperatures_K), 6):
            chunk = ",".join(f"{value:.16g}" for value in table.temperatures_K[start:start + 6])
            commands.append(f"MPTEMP,{start + 1},{chunk}")
        for start in range(0, len(table.values_SI), 6):
            chunk = ",".join(f"{value:.16g}" for value in table.values_SI[start:start + 6])
            commands.append(f"MPDATA,{label},{material_number},{start + 1},{chunk}")
    return commands
