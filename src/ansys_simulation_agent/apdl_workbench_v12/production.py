"""Recompile the verified BPR production channel without materializing duplicate run data."""

from fractions import Fraction
from hashlib import sha256
from math import fsum, isclose
from pathlib import Path

import numpy as np

from ansys_simulation_agent.apdl_bpr_r2.release import quiet_setup
from ansys_simulation_agent.apdl_platform_phase2 import decks, package
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_workbench import project, results
from ansys_simulation_agent.apdl_workbench_v11 import production as archived
from ansys_simulation_agent.laser_source.exposed_mapping import projected_gaussian_load


def ascii_deck(lines):
    return "".join(line+"\n" for line in lines).encode("ascii")


def sha(raw):
    return sha256(raw).hexdigest().upper()


def ledger_flux(lines):
    return {int(item[1]): float(item[5]) for line in lines if line.startswith("SFE,")
            for item in [line.split(",")] if item[2:5] == ["6","HFLUX","0"]}


def compile_project(*args,**kwargs):
    raise ValueError("Use a V1.4 substrate project. Private archives are not distributed.")
compare = source_crosscheck = compile_project
