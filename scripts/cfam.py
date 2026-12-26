"""Start APDL Research Workbench V1.4."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))

from ansys_simulation_agent import storage
storage.configure_process_storage()
from ansys_simulation_agent.apdl_workbench_v14.cli import main

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as error:
        print(f"CFAM-Sim: {error}", file=sys.stderr)
        raise SystemExit(1)
