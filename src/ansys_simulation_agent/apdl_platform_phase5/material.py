"""Small-strain elasticity in material axes, using explicit SI property tables."""

from dataclasses import dataclass
from pathlib import Path
import tomllib

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file
from ansys_simulation_agent.materials.orthotropic_composite import (
    engineering_strain_to_tensor, strain_tensor_to_engineering,
)
from ansys_simulation_agent.materials.temperature_dependent_structural import (
    accumulated_strain_from_instantaneous,
)


PAIRS = ((0, 1), (1, 2), (0, 2))
CLASSES = {"SYNTHETIC_BENCHMARK", "LITERATURE_EXPLORATION", "MEASURED"}


def vector(raw, size):
    a = np.asarray(raw, dtype=float)
    require(a.shape == (size,) and np.isfinite(a).all(), f"Expected {size} finite directional values")
    return a


def grid(raw, lo, hi):
    a = np.asarray(raw, dtype=float)
    require(a.ndim == 1 and a.size and np.isfinite(a).all() and lo <= a[0] <= a[-1] <= hi
            and np.all(np.diff(a) > 0), "Invalid material grid")
    return a


def position(knots, point, bounds):
    require(np.isfinite(point) and bounds[0] <= point <= bounds[1], "Mechanical material range exceeded")
    if len(knots) == 1:
        return 0, 0, 0.
    j = int(np.clip(np.searchsorted(knots, point), 1, len(knots)-1))
    return j-1, j, float((point-knots[j-1])/(knots[j]-knots[j-1]))


def compliance(entry, symmetry):
    if symmetry == "isotropic":
        E, nu = float(entry["E_Pa"]), float(entry["nu"])
        require(np.isfinite(E) and E > 0 and -1 < nu < .5, "Invalid isotropic E or Poisson ratio")
        e, p, g = np.full(3, E), np.full(3, nu), np.full(3, E/(2*(1+nu)))
    else:
        e = vector(entry["E_xyz_Pa"], 3)
        p = vector(entry["nu12_23_13"], 3)
        g = vector(entry["G12_23_13_Pa"], 3)
    require(np.all(e > 0) and np.all(g > 0), "E and G must be strictly positive")
    matrix = np.diag(1/np.r_[e, g])
    reciprocal = []
    for (i, j), ratio in zip(PAIRS, p, strict=True):
        matrix[i, j] = matrix[j, i] = -ratio/e[i]
        reciprocal.append(ratio*e[j]/e[i])
    if "nu21_32_31" in entry:
        require(np.allclose(vector(entry["nu21_32_31"], 3), reciprocal, atol=1e-12, rtol=1e-10),
                "Reciprocal Poisson ratios disagree")
    require(np.isfinite(matrix).all() and np.linalg.eigvalsh(matrix).min() > 0,
            "Orthotropic compliance is not positive definite")
    return matrix


def engineering_constants(compliance_matrix):
    e = 1/np.diag(compliance_matrix)[:3]
    return np.r_[e, [-compliance_matrix[i, j]*e[i] for i, j in PAIRS],
                 1/np.diag(compliance_matrix)[3:]]


def strain_transform(basis):
    """Map global engineering strain to local. Its transpose maps local stress to global."""
    return np.column_stack([strain_tensor_to_engineering(basis.T @ engineering_strain_to_tensor(x) @ basis)
                            for x in np.eye(6)])


@dataclass(frozen=True)
class Card:
    name: str
    classification: str
    source: str
    symmetry: str
    temperature_bounds_K: tuple
    alpha_bounds: tuple
    T_knots: np.ndarray
    alpha_knots: np.ndarray
    compliance_knots: np.ndarray
    reference_K: float
    reference_alpha: float
    initial_reference: str
    gel_alpha: float | None
    cte_type: str
    cte_reference_K: float
    cte_K: np.ndarray
    cte: np.ndarray
    shrinkage_type: str
    shrinkage_alpha: np.ndarray
    shrinkage: np.ndarray

    @classmethod
    def parse(cls, name, raw):
        symmetry, classification = raw["symmetry"], raw["classification"]
        require(symmetry in {"isotropic", "orthotropic"} and classification in CLASSES
                and isinstance(raw["source"], str) and raw["source"].strip(),
                "Mechanical symmetry and parameter source must be declared")
        T_range = tuple(vector(raw["temperature_range_K"], 2))
        a_range = tuple(vector(raw["alpha_range"], 2))
        require(0 < T_range[0] < T_range[1] and 0 <= a_range[0] < a_range[1] <= 1,
                "Invalid applicability bounds in Kelvin or alpha")
        reference_K, reference_alpha = float(raw["reference_K"]), float(raw["reference_alpha"])
        require(T_range[0] <= reference_K <= T_range[1] and a_range[0] <= reference_alpha <= a_range[1]
                and raw["initial_reference"] in {"CARD", "ACCEPTED_INITIAL_STATE"}, "Invalid reference state")
        gel = float(raw["gel_alpha"]) if "gel_alpha" in raw else None
        require(gel is None or a_range[0] <= gel <= a_range[1], "Gel threshold outside the card range")
        t_values = grid(raw["elastic_temperature_K"], *T_range)
        a_values = grid(raw["elastic_alpha"], *a_range)
        require((len(t_values) == 1 or tuple(t_values[[0,-1]]) == T_range)
                and (len(a_values) == 1 or tuple(a_values[[0,-1]]) == a_range)
                and len(raw["elastic"]) == len(t_values)*len(a_values), "Incomplete temperature/alpha elastic table")
        s = np.stack([compliance(entry, symmetry) for entry in raw["elastic"]])
        s = s.reshape(len(t_values), len(a_values), 6, 6)
        thermal = raw["thermal"]
        cte_type = thermal["definition"]
        require(cte_type in {"INSTANTANEOUS", "SECANT_FROM_REFERENCE"}, "Declare the CTE convention")
        cte_T = grid(thermal["temperature_K"], *T_range)
        cte = np.stack([vector(v, 3) for v in thermal["directional_1_K"]])
        cte_ref = float(thermal.get("reference_K", reference_K))
        require((len(cte_T) == 1 or tuple(cte_T[[0,-1]]) == T_range) and len(cte) == len(cte_T)
                and T_range[0] <= cte_ref <= T_range[1], "Incomplete CTE temperature range")
        shrink = raw["chemical"]
        mode = shrink["definition"]
        require(mode in {"NONE", "DIRECTIONAL_LINEAR_FRACTION", "ISOTROPIC_VOLUME_FRACTION"},
                "Declare linear or volumetric shrinkage explicitly")
        if mode == "NONE":
            sa, sv = np.array(a_range), np.zeros((2,3))
        else:
            sa = grid(shrink["alpha"], *a_range)
            sv = np.stack([vector(v, 3 if mode == "DIRECTIONAL_LINEAR_FRACTION" else 1)
                           for v in shrink["cumulative_positive_fraction"]])
            require(len(sv) == len(sa) >= 2 and tuple(sa[[0,-1]]) == a_range
                    and np.all((0 <= sv) & (sv < 1)) and np.all(np.diff(sv, axis=0) >= 0),
                    "Shrinkage must be monotone and span the applicable alpha grid")
        for array in (t_values, a_values, s, cte_T, cte, sa, sv):
            array.setflags(write=False)
        return cls(name, classification, raw["source"], symmetry, T_range, a_range, t_values,
                   a_values, s, reference_K, reference_alpha, raw["initial_reference"], gel, cte_type,
                   cte_ref, cte_T, cte, mode, sa, sv)

    def compliance(self, T, alpha):
        i, j, t = position(self.T_knots, T, self.temperature_bounds_K)
        k, l, a = position(self.alpha_knots, alpha, self.alpha_bounds)
        s = self.compliance_knots
        return (1-t)*((1-a)*s[i,k] + a*s[i,l]) + t*((1-a)*s[j,k]+a*s[j,l])

    def thermal_strain(self, T, ref):
        for point in (T, ref):
            position(self.cte_K, point, self.temperature_bounds_K)
        if len(self.cte_K) == 1:
            return self.cte[0]*(T-ref)
        if self.cte_type == "INSTANTANEOUS":
            return np.array([accumulated_strain_from_instantaneous(tuple(self.cte_K), tuple(coeff), ref, T)
                             for coeff in self.cte.T])
        return np.array([np.interp(T, self.cte_K, coeff)*(T-self.cte_reference_K)
                         - np.interp(ref, self.cte_K, coeff)*(ref-self.cte_reference_K)
                         for coeff in self.cte.T])

    def chemical_strain(self, alpha, ref):
        for point in (alpha, ref):
            position(self.shrinkage_alpha, point, self.alpha_bounds)
        end = np.array([np.interp(alpha, self.shrinkage_alpha, f) for f in self.shrinkage.T])
        begin = np.array([np.interp(ref, self.shrinkage_alpha, f) for f in self.shrinkage.T])
        if self.shrinkage_type == "ISOTROPIC_VOLUME_FRACTION":
            return np.repeat(np.cbrt(1-end[0])-np.cbrt(1-begin[0]), 3)
        return begin-end


@dataclass(frozen=True)
class Library:
    cards: dict
    assignments: dict
    identity: str

    def for_element(self, material_id, region):
        key = self.assignments.get((int(material_id), str(region)),
                                   self.assignments.get((int(material_id), "*")))
        require(key in self.cards, f"Missing mechanics assignment for material {material_id}, region {region}")
        return self.cards[key]


def load_library(path, purpose):
    path = Path(path)
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    require(raw["schema"] == "APDL_PHASE5_ELASTIC_CARDS_V1" and raw["units"] == "SI"
            and purpose in {"benchmark", "exploration", "prediction"}, "Invalid mechanical material card contract")
    cards = {name: Card.parse(name, d) for name, d in raw["cards"].items()}
    allowed = {"benchmark": CLASSES, "exploration": {"LITERATURE_EXPLORATION", "MEASURED"},
               "prediction": {"MEASURED"}}
    require(cards and all(card.classification in allowed[purpose] for card in cards.values()),
            "Material provenance does not support this analysis purpose")
    assignments = {}
    for row in raw["assignment"]:
        key = row["material_id"], row["region"]
        require(type(key[0]) is int and key[0] > 0 and isinstance(key[1], str) and key[1]
                and key not in assignments and row["card"] in cards, "Invalid or ambiguous material assignment")
        assignments[key] = row["card"]
    require(assignments, "Missing material-to-region assignments")
    return Library(cards, assignments, sha_file(path))
