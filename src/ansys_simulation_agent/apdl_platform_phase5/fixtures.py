"""Named frozen inputs to the Phase 5 synthetic validation, separate from the solver."""

import json
from pathlib import Path

from ansys_simulation_agent.apdl_platform.paths import PROJECT
from ansys_simulation_agent.apdl_platform_phase3.history import require, verified_sha
from .history import CommittedHistory
from .material import load_library
from .mechanics import Mechanics, Schedule


RESULTS = PROJECT/"results"
TEMPLATES = PROJECT/"config/apdl_templates/continuous_fiber_thermoset"
MATERIAL = TEMPLATES/"mechanics_phase5_synthetic.toml"
PROCESS = TEMPLATES/"mechanics_phase5_probe_schedule.toml"
PHASE4_INDEX = RESULTS/"apdl_platform_phase4/20261202/native_closeout/final/PHASE4_NATIVE_CLOSEOUT_FINAL_SHA256.json"
PHASE4_PIN = "RETIRED_NOT_A_PUBLIC_INPUT"
V31_SEAL = RESULTS/"real_case2a_platform_closeout/20261125/sealed_v31_science/V31_NATIVE_SCIENCE_SEAL.json"
EXPLICIT = "apdl_phase4_production_hgen_20261202"
ADIABATIC = "apdl_phase4_hgen_adiabatic_trials_20261202"


def archive(name):
    return CommittedHistory(RESULTS/"apdl_smp_candidates"/name, RESULTS/"apdl_smp_runs"/(name+"_r1"),
                            PHASE4_INDEX, PHASE4_PIN)


def mechanics_fixture():
    source = archive(ADIABATIC)
    library = load_library(MATERIAL, "benchmark")
    return source, Mechanics(source.mesh, library, Schedule.load(PROCESS), source.identity)


def protected_evidence():
    verified_sha(PHASE4_INDEX, PHASE4_PIN)
    phase4 = json.loads(PHASE4_INDEX.read_bytes())
    phase4_pins = dict(phase4["files"])
    for path, value in phase4_pins.items():
        verified_sha(path, value)
    v31 = json.loads(V31_SEAL.read_bytes())
    for name, proof in v31["files"].items():
        verified_sha(V31_SEAL.parent/name, proof["sha256"])
    n_rst = sum(Path(name).suffix.lower() == ".rst" and Path(name).parts[0] == "native" for name in v31["files"])
    require(n_rst == 130 and v31["status"]["observed_solves"] == 130, "Incomplete frozen V3.1 RST archive")
    audit = json.loads((V31_SEAL.parent/"comparison/NATIVE_STRUCTURAL_AUDIT.json").read_bytes())
    return {"Phase4_index_entries_rechecked": len(phase4_pins),
            "Phase4_prior_indexes_preserved": phase4["preserved_indexes_rechecked"],
            "V31_seal_entries_rechecked": len(v31["files"]), "V31_protected_RST_count": n_rst,
            "V31_status": v31["status"], "V31_science_review": audit["science_review"],
            "V31_comparison": audit["independent_FE_comparison"]}
