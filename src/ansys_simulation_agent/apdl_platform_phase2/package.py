import hashlib

from pathlib import Path

import shutil

import sys

from ansys_simulation_agent.apdl_bpr_r2.reader import MAX_NODES

from ansys_simulation_agent.apdl_platform.paths import PROJECT, project_path

from ansys_simulation_agent.apdl_platform_smp import runner as smp

from ansys_simulation_agent.apdl_platform_smp.evidence import read_json, sha, write_json

from ansys_simulation_agent.apdl_platform_smp.surface import SurfaceCase, need, save_lines

from . import decks

from .state import encode

def model_pin(root, release):
    names = ("case.toml", "materials/track.toml", "thermal/mesh.npz", "thermal/STEP_EQUIVALENCE.json",
             "thermal/model.inp", "config/ack_case.toml")
    return {"source_release_sha256": sha(root/"OFFLINE_RELEASE.json"),
            "payload_sha256": hashlib.sha256(encode({n: release["files"][str(root/n)] for n in names})).hexdigest().upper()}
