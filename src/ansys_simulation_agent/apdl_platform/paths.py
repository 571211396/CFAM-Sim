from pathlib import Path
import os
import sys


from ansys_simulation_agent.portable import ROOT as PROJECT, WORK, DRIVE
RESULTS = WORK / "results"
V31 = V12 = PROJECT / "engine"
DOCUMENTS = PROJECT / "config/apdl_templates"


def project_path(value):
    path = Path(value).resolve()
    if path.drive.upper() != DRIVE or not any(path.is_relative_to(p) for p in (PROJECT, WORK)):
        raise ValueError(f"Use a project path on the workspace volume {path}")
    return path


def connect_frozen_workflows():
    """Resolve the accepted engines without changing their signed sources."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(V31))
    import paths_local  # Registers each approved engine directory.

    work = project_path(RESULTS / "real_case2a_platform_work/cache")
    work.mkdir(parents=True, exist_ok=True)
    for name in ("TEMP", "TMP", "TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME"):
        os.environ[name] = str(work)
    return paths_local
