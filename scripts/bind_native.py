"""Bind a user's own preflight case. No MAPDL, license query or DPF server is started."""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(1, str(ROOT / "engine/thermal"))
from signed_process_dpf import result_header
from ansys_simulation_agent import storage, distribution
from ansys_simulation_agent.portable import ANSYS, WORK, endpoint
from ansys_simulation_agent.apdl_bpr_r2.reader import MAX_NODES
from ansys_simulation_agent.apdl_platform_smp.surface_run import vector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time-s", type=float, required=True, help="Local time of the sole result set, in seconds")
    t = parser.parse_args().time_s
    storage.configure_process_storage()
    distribution.program_pins()
    directory = WORK / "workbench/local"
    if directory.resolve() != directory or not directory.is_dir():
        raise ValueError(f"Create {directory} and populate the three reference files first. See docs/native.md.")
    if not isfinite(t) or t <= 0:
        raise ValueError("Expected positive local set time in seconds")
    reference = {}
    for role, name in (("rth", "reference.rth"), ("db", "reference.db"), ("apdl_temp", "temperature.txt")):
        path = directory / name
        limit = 16 if role == "apdl_temp" else 512
        if not path.is_file() or path.resolve() != path or not 0 < path.stat().st_size < limit * 1024**2:
            raise ValueError(f"Missing, redirected, empty or oversized preflight file: {name}")
        reference[role] = {"path": str(path), "sha256": distribution.digest(path)}
    header = result_header(directory / "reference.rth")
    if not (header["PrecKey"] == 0 and header["nsets"] == 1 and 0 < header["nnod"] <= MAX_NODES
            and header["nelm"] > 0):
        raise ValueError("Expected a small, single-set binary64 thermal result. See docs/native.md.")
    vector((directory / "temperature.txt").read_bytes(), header["nnod"])
    reference.update(nodes=header["nnod"], elements=header["nelm"], native_time_s=t)
    spec = {"reference": reference, "ansys_root": str(ANSYS), "python": str(Path(sys.executable).resolve()),
            "endpoint_sha256": sha256(endpoint().encode("ascii")).hexdigest()}
    target = directory / "native.json"
    dependencies = distribution.installation_pins()
    with target.open("x", encoding="utf-8") as stream:
        json.dump(spec, stream, allow_nan=False, indent=2)
    distribution.readback()
    print(f"Bound {len(dependencies)} local runtime files and {header['nnod']} reference nodes to {target}")
    print("Pending at run time: license availability, protected DPF comparison, resource and Job checks.")


if __name__ == "__main__":
    main()
