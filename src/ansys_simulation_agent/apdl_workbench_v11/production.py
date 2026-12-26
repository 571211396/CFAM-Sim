"""Unified project planning and dispatch for the frozen BPR production family."""

from fractions import Fraction
from hashlib import sha256
import math
from pathlib import Path
import sys

import numpy as np

from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase3.history import SurfaceArchive, require, verified_sha, sha_file
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_workbench import native, project, results


PRODUCTION_SCHEMA = "APDL_WORKBENCH_PRODUCTION_V11"
BACKENDS = ("SMALL_REFERENCE", "BATCH_SMP_PRODUCTION", "FROZEN_COMPATIBILITY")


def index():
    return {}
def load(*args, **kwargs):
    raise ValueError("Use a V1.4 project. Legacy archive workflows are private.")
make_project = timeline = verified_windows = plan = scale_envelope = launch_argv = load
def route_builder(path):
    return BACKENDS[0]
