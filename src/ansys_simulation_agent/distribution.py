"""Bind this code distribution, its execution environment and the user's local files."""
from pathlib import Path
import hashlib
import importlib.metadata as metadata
import json
import sys
import math
from .portable import ROOT, WORK, ANSYS, MAPDL, endpoint


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest().upper()


def program_pins():
    manifest = ROOT/"config/program.json"
    raw = manifest.read_bytes()
    expected = json.loads(raw)
    owned = {p.relative_to(ROOT).as_posix() for folder in ("src","engine","scripts")
             for p in (ROOT/folder).rglob("*.py")}
    if not owned or set(expected) != owned | {"config/storage.toml"}:
        raise ValueError("Program inventory differs from this distribution")
    pins = {str(manifest):hashlib.sha256(raw).hexdigest().upper()}
    for name, pin in expected.items():
        path = ROOT/name
        if path.resolve(strict=True)!=path or not path.is_relative_to(ROOT) or digest(path)!=pin:
            raise ValueError(f"Source integrity error: {name}")
        pins[str(path)] = pin
    return pins


def templates(root):
    if root not in (ROOT/"engine/thermal", ROOT/"engine/structural"):
        raise ValueError("Invalid template root")
    pins = program_pins()
    return {"files":pins, "code":{Path(p).relative_to(ROOT).as_posix():v for p,v in pins.items()
                                 if Path(p).suffix == ".py"},
            "backend":{"name":"ANSYS_BATCH_SMP","threads":1}}


def installation_pins():
    """Bind tool identity and the *local* license endpoint. Never copy licenses or contact a server here."""
    if not MAPDL.is_file() or ANSYS.name.lower()!="v251":
        raise RuntimeError("Native publication requires Mechanical APDL 2025 R1. Set CFAM_ANSYS_ROOT to v251.")
    endpoint()
    files = [Path(sys.executable), Path(sys._base_executable), MAPDL, MAPDL.with_name("ANSYS.exe"),
             ANSYS/"licensingclient/winx64/lmutil.exe", ANSYS/"licensingclient/winx64/ansyscl.exe",
             ANSYS/"licensingclient/winx64/ansysli_util.exe", ANSYS/"aisol/bin/winx64/Ans.Dpf.Grpc.exe"]
    for package in ("ansys-dpf-core","numpy","scipy","psutil"):
        try:
            dist = metadata.distribution(package)
        except metadata.PackageNotFoundError as exc:
            raise RuntimeError("Native dependencies missing. Install requirements-native.txt") from exc
        if package=="ansys-dpf-core" and dist.version!="0.16.1":
            raise RuntimeError("Native DPF protocol expects ansys-dpf-core 0.16.1")
        files.extend(dist.locate_file(f) for f in dist.files or () if f.name in
                     ("RECORD","METADATA","_psutil_windows.pyd","__init__.py") or
                     f.suffix.lower() in (".dll",".pyd") and package in ("psutil","ansys-dpf-core"))
    pins = {}
    for f in files:
        if not f.is_file():
            raise RuntimeError(f"Required local runtime missing: {f.name}. Check docs/native.md")
        pins[str(f.resolve(strict=True))] = digest(f)
    return pins


def license_inputs():
    pins = installation_pins()
    spec = WORK/"workbench/local/native.json"
    if not spec.is_file() or spec.resolve()!=spec:
        raise RuntimeError("Bind local runtime and DPF startup reference first. See docs/native.md")
    raw = spec.read_bytes()
    data = json.loads(raw)
    if (data["endpoint_sha256"]!=hashlib.sha256(endpoint().encode("ascii")).hexdigest() or
            data["ansys_root"]!=str(ANSYS) or data["python"]!=str(Path(sys.executable).resolve())):
        raise ValueError("Local binding changed. Review and bind again in a fresh workspace.")
    pins[str(spec)]=hashlib.sha256(raw).hexdigest().upper()
    return pins


def readback():
    """Require a trusted, local one-set RTH before preparing a native candidate."""
    spec = WORK/"workbench/local/native.json"
    if not spec.is_file():
        raise RuntimeError("No local DPF reference. See docs/native.md")
    data = json.loads(spec.read_bytes())["reference"]
    for role in ("rth","db","apdl_temp"):
        item = data[role]
        file = Path(item["path"])
        if (not file.is_relative_to(WORK/"workbench/local") or file.resolve(strict=True)!=file
                or digest(file)!=item["sha256"]):
            raise ValueError("Local DPF reference changed: "+role)
    if not 0<data["nodes"] or not 0<data["elements"] or not math.isfinite(data["native_time_s"]):
        raise ValueError("Invalid native reference dimensions")
    return data
