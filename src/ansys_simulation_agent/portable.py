"""Relocatable paths. Only local Windows volumes are supported by the Job guard."""
import os
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[2]
SYSTEM = os.environ.get("SystemDrive", "C:").upper()
DRIVE = ROOT.drive.upper()


def directory(key, default):
    original = Path(os.environ.get(key) or default).expanduser()
    path = original.resolve()
    if (not original.is_absolute() or path != original or path.drive.upper() != DRIVE
            or not re.fullmatch(r"[A-Z]:", DRIVE) or path == Path(path.anchor)):
        raise ValueError(f"{key}: choose an absolute, local directory on the installation drive without a junction")
    return path


WORK = directory("CFAM_WORKSPACE", ROOT)
RUNTIME = directory("CFAM_SCRATCH", WORK/".cfam")
if DRIVE == SYSTEM or not str(RUNTIME).isascii():
    raise ValueError("Choose a non-system drive. Set CFAM_SCRATCH to an ASCII path on it if needed.")
if RUNTIME in (WORK, ROOT) or WORK.is_relative_to(RUNTIME) or ROOT.is_relative_to(RUNTIME):
    raise ValueError("CFAM_SCRATCH must be a separate run directory")


def ansys_root():
    custom = os.getenv("CFAM_ANSYS_ROOT") or os.getenv("AWP_ROOT251")
    if custom:
        if not Path(custom).is_absolute():
            raise ValueError("CFAM_ANSYS_ROOT must name an absolute v251 directory")
        return Path(custom).resolve()
    if os.getenv("ANSYS251_DIR"):
        return Path(os.environ["ANSYS251_DIR"]).resolve().parent
    default = Path(os.environ.get("ProgramFiles", "Program Files"))/"ANSYS Inc/v251"
    for folder in [default]+[Path(f"{d}:/Program Files/ANSYS Inc/v251")
                             for d in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if os.path.isdir(f"{d}:/")]:
        if (folder/"ansys/bin/winx64/ANSYS251.exe").is_file():
            return folder.resolve()
    return default.resolve()


ANSYS = ansys_root()
MAPDL = ANSYS/"ansys/bin/winx64/ANSYS251.exe"


def endpoint():
    target = os.getenv("ANSYSLMD_LICENSE_FILE", "")
    if not re.fullmatch(r"[1-9][0-9]{0,4}@[A-Za-z0-9._-]+", target) or int(target.split("@")[0])>65535:
        raise RuntimeError("Set ANSYSLMD_LICENSE_FILE to one licensed FlexNet port@host. See docs/native.md")
    return target


def initialize():
    os.environ["CFAM_HOME"] = str(ROOT)
    os.environ["CFAM_WORKSPACE"] = str(WORK)
    os.environ["CFAM_SCRATCH"] = str(RUNTIME)
    os.environ["CFAM_ANSYS_ROOT"] = str(ANSYS)
    for folder in [ROOT/"workbench/user_projects", WORK/"workbench/user_projects",
                   WORK/"results/apdl_smp_runs", WORK/"results/apdl_smp_candidates",
                   WORK/"results/real_case2a_native_start_claims", WORK/"workbench/v14/runtime",
                   RUNTIME/"cache", RUNTIME/"tmp", RUNTIME/"runs", RUNTIME/"project_temp"]:
        if folder.resolve() != folder:
            raise RuntimeError("Unexpected redirected data directory: "+str(folder))
        folder.mkdir(exist_ok=True,parents=True)
    os.environ["MPLCONFIGDIR"] = str(RUNTIME/"cache")
