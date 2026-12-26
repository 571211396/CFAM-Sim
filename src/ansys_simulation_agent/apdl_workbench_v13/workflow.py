"""Prepare an editable substrate project and its downstream structural handoff."""

from pathlib import Path

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_workbench import project, stages

from . import parametric, thermal_tracks


def new_project(identifier, title=None):
    doc = parametric.new_project(identifier,title)
    substrate = doc["materials"][0]
    # The template substrate is inert. It can carry elastic stress at t=0
    # with its initial reference and no gel threshold or chemical contraction.
    substrate["mechanical"] = stages.card_entry(substrate,thermal_only=True)
    return doc


def thermal_stage(path, output):
    path = Path(path).resolve(strict=True)
    compiled = thermal_tracks.compile_document(parametric.upgrade(project.read_project(path)),path.parent)
    model = compiled.model
    if model.doc["mode"] == "THERMAL_CURE_RESIDUAL":
        library = stages.mechanics_library(model,thermal_only=False)
        for mid, raw in model.cards.items():
            if not raw["cure"]["reactive"]:
                card = library.cards[f"m{mid}"]
                require(card.gel_alpha is None and raw["mechanical"].get("chemical",{}).get("definition") == "NONE",
                        f"惰性材料 {mid} 需要不含凝胶阈值和化学收缩的独立力学卡")
    return thermal_tracks.thermal_stage(path,output)
