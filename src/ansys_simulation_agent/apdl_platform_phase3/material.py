"""Provenance-typed cure material cards, independent of the thermal solver."""

from dataclasses import dataclass
import math
from pathlib import Path
import tomllib

from ansys_simulation_agent.cure.kinetics import ArrheniusTerm, AutocatalyticKinetics, NthOrderKinetics
from ansys_simulation_agent.cure.reaction_heat import ReactionHeatBasis, ReactionHeatModel

from .history import require, sha_file, verified_sha


UNITS = {"temperature": "K", "time": "s", "A": "s^-1", "activation_energy": "J/mol",
         "reaction_enthalpy": "J/kg", "density": "kg/m^3", "alpha": "1"}
CLASSIFICATIONS = {"SYNTHETIC_BENCHMARK", "EXPERIMENTALLY_CHARACTERIZED", "LITERATURE_EXPLORATORY"}


def number(value, field, *, minimum=0, maximum=math.inf, positive=False):
    require(type(value) in (int, float) and math.isfinite(value)
            and minimum <= value <= maximum and (not positive or value > 0), f"Invalid {field}")
    return float(value)


def present(value, field):
    require(isinstance(value, str) and bool(value.strip()), f"Missing {field}")
    return value


def evidence(root, pin):
    require(isinstance(pin, dict) and set(pin) == {"path", "sha256"}, "Source evidence requires a path and SHA-256")
    return verified_sha(root / present(pin["path"], "source path"), pin["sha256"])


@dataclass(frozen=True)
class Law:
    name: str
    model: NthOrderKinetics | AutocatalyticKinetics
    temperature_range_K: tuple[float, float]
    alpha_range: tuple[float, float]
    source: str


@dataclass(frozen=True)
class Binding:
    law: Law | None
    initial_alpha: float | None
    initial_source: str
    density_kg_m3: float | None = None
    heat: ReactionHeatModel | None = None


@dataclass(frozen=True)
class Card:
    name: str
    classification: str
    formulation: str
    batch: str
    source: str
    sha256: str
    regions: dict


def load_law(raw, root, classification):
    name = present(raw["id"], "law ID")
    source = present(raw["source"], "kinetics source")
    bounds = tuple(number(value, "temperature range", positive=True)
                   for value in raw["temperature_range_K"])
    alphas = tuple(number(value, "alpha range", maximum=1) for value in raw["alpha_range"])
    require(len(bounds) == len(alphas) == 2 and bounds[0] < bounds[1] and alphas[0] < alphas[1],
            f"Invalid model applicability range: {name}")
    require(raw.get("diffusion", "none") == "none",
            "Diffusion or vitrification requires a validated extension")
    if classification != "SYNTHETIC_BENCHMARK":
        fit = raw["fit"]
        present(fit["error_metric"], "fit error metric")
        present(fit["error_unit"], "fit error unit")
        number(fit["error"], "fit error")
        fit_pin = evidence(root, fit["document"])
        validation_pin = evidence(root, fit["validation"])
        require(fit_pin != validation_pin, "Separate fit and validation evidence is required")

    def term(a, e):
        return ArrheniusTerm(number(raw[a], a, positive=True), number(raw[e], e))

    exponent = number(raw["n"], "reaction order", positive=True)
    if raw["model"] == "nth_order":
        model = NthOrderKinetics(term("A_s_inv", "E_J_mol"), exponent)
    elif raw["model"] == "kamal_sourour":
        model = AutocatalyticKinetics(term("A_s_inv", "E_J_mol"), term("A2_s_inv", "E2_J_mol"),
                                      number(raw["m"], "autocatalytic order", positive=True), exponent)
    else:
        raise ValueError(f"Unsupported cure law: {raw['model']}")
    return Law(name, model, bounds, alphas, source)


def load_card(path, *, purpose):
    path = Path(path).resolve(strict=True)
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    classification = data["card"]["classification"]
    require(classification in CLASSIFICATIONS,
            "Incomplete cure material evidence. Complete the material card before requesting a prediction.")
    required = {"benchmark": "SYNTHETIC_BENCHMARK", "prediction": "EXPERIMENTALLY_CHARACTERIZED",
                "exploratory": "LITERATURE_EXPLORATORY"}
    require(purpose in required and classification == required[purpose],
            f"Material classification {classification} is not approved for purpose {purpose}")
    require(data["card"]["schema"] == "PHASE3_CURE_MATERIAL_V1" and data["units"] == UNITS,
            "Unexpected material schema or units. Use declared SI and Kelvin.")
    root = path.parent
    laws = {}
    for raw in data.get("law", []):
        law = load_law(raw, root, classification)
        require(law.name not in laws, "Duplicate cure law")
        laws[law.name] = law
    regions = {}
    for raw in data["region"]:
        material_id = raw["material_id"]
        require(type(material_id) is int and material_id > 0, "A positive integer thermal material ID is required")
        key = material_id, present(raw["name"], "material region")
        require(key not in regions, f"Duplicate material region {key}")
        source = present(raw["initial_source"], "initial-state source")
        if raw["law"] == "inert":
            require("initial_alpha" not in raw and "reaction_heat" not in raw and "density_kg_m3" not in raw,
                    "An inert region has no cure state or reaction heat")
            regions[key] = Binding(None, None, source)
            continue
        require(raw["law"] in laws, f"Undefined law for {key}")
        law = laws[raw["law"]]
        initial = number(raw["initial_alpha"], "initial_alpha", minimum=law.alpha_range[0],
                         maximum=law.alpha_range[1])
        if classification != "SYNTHETIC_BENCHMARK":
            evidence(root, raw["initial_evidence"])
        heat = density = None
        if "reaction_heat" in raw:
            quantity = raw["reaction_heat"]
            present(quantity["source"], "reaction enthalpy and mass-basis source")
            require(quantity["reference"] == "FULL_REACTION_ALPHA_0_TO_1",
                    "Total reaction enthalpy must refer to full reaction, not residual heat")
            basis = ReactionHeatBasis(quantity["basis"])
            fraction = quantity.get("resin_mass_fraction")
            if fraction is not None:
                fraction = number(fraction, "resin mass fraction", maximum=1, positive=True)
                present(quantity["fraction_source"], "resin mass fraction source")
            if classification != "SYNTHETIC_BENCHMARK":
                evidence(root, quantity["evidence"])
            heat = ReactionHeatModel(number(quantity["enthalpy_J_kg"], "total reaction enthalpy", positive=True),
                                     basis, fraction)
            heat.validate()
            density = number(raw["density_kg_m3"], "density of thermal region", positive=True)
            present(raw["density_source"], "density source")
        regions[key] = Binding(law, initial, source, density, heat)
    require(regions, "One or more explicit material-region bindings are required")
    identity = data["card"]
    return Card(present(identity["name"], "material name"), classification,
                present(identity["formulation"], "formulation"), present(identity["batch"], "batch"),
                present(identity["source"], "card source"), sha_file(path), regions)
