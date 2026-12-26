"""Central storage policy and guarded MAPDL launch boundary.

The policy is intentionally fail-closed.  A missing or invalid configuration
never falls back to a user profile, Windows TEMP, the current directory, or C:.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tomllib
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
from .portable import WORK as PROJECT_ROOT, DRIVE, RUNTIME, SYSTEM
DEFAULT_STORAGE_CONFIG = PACKAGE_ROOT / "config" / "storage.toml"
_SAFE_PREFIX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class StoragePolicyError(RuntimeError):
    """A fail-closed project storage-policy violation."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


@dataclass(frozen=True)
class StoragePaths:
    config_path: Path
    system_drive: str
    runtime_drive: str
    project_root: Path
    mapdl_run_root: Path
    mapdl_temp_root: Path
    cache_root: Path
    general_temp_root: Path
    storage_root: Path
    migrated_project_data_root: Path
    report_root: Path
    permanent_results_root: Path
    free_space_gib: Mapping[str, float]
    largest_observed_working_directory_gib: float

    @property
    def project_temp_root(self) -> Path:
        """Authoritative name; general_temp_root remains a Python API alias."""
        return self.general_temp_root


@dataclass(frozen=True)
class StorageGuardReport:
    status: str
    run_location: str
    temporary_directory: str
    cache_root: str
    permanent_results_root: str
    runtime_drive: str
    free_space_gib: float
    run_size_class: str
    minimum_free_space_gib: float
    historical_largest_run_gib: float
    exact_prediction_available: bool = False

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _normal_drive(value: str) -> str:
    drive = value.strip().upper()
    if len(drive) == 1:
        drive += ":"
    if not re.fullmatch(r"[A-Z]:", drive):
        raise StoragePolicyError("BLOCKED_INVALID_STORAGE_CONFIG", f"invalid drive {value!r}")
    return drive


def _resolved(path: Path) -> Path:
    return path.expanduser().resolve(strict=False)


def _drive(path: Path) -> str:
    return _normal_drive(path.drive)


def _is_within(path: Path, root: Path) -> bool:
    try:
        _resolved(path).relative_to(_resolved(root))
        return True
    except ValueError:
        return False


def _validate_root(path: Path, expected_drive: str, label: str) -> Path:
    resolved = _resolved(path)
    if not resolved.is_absolute():
        raise StoragePolicyError(
            "BLOCKED_INVALID_STORAGE_CONFIG", f"{label} is not absolute: {resolved}"
        )
    if _drive(resolved) != expected_drive:
        code = "BLOCKED_SYSTEM_DRIVE_STORAGE" if _drive(resolved) == "C:" else "BLOCKED_UNAPPROVED_RUNTIME_STORAGE"
        raise StoragePolicyError(code, f"{label} resolves to {resolved}")
    return resolved


def load_storage_paths(config_path: Path | None = None) -> StoragePaths:
    """Load the sole project storage configuration without fallback."""
    selected = _resolved(config_path or DEFAULT_STORAGE_CONFIG)
    if not selected.is_file():
        raise StoragePolicyError(
            "BLOCKED_STORAGE_CONFIG_MISSING", f"storage configuration not found: {selected}"
        )
    with selected.open("rb") as stream:
        raw = tomllib.load(stream)
    if raw.get("schema_version") != 1:
        raise StoragePolicyError("BLOCKED_INVALID_STORAGE_CONFIG", "unsupported schema_version")

    system_drive, runtime_drive = SYSTEM, DRIVE
    raw.update(system_drive=SYSTEM, runtime_drive=DRIVE, project_root=str(PROJECT_ROOT),
               storage_root=str(RUNTIME), permanent_results_root=str(PROJECT_ROOT/"results"))
    for key, role in {"mapdl_run_root":"runs","mapdl_temp_root":"tmp","cache_root":"cache",
                      "project_temp_root":"project_temp","migrated_project_data_root":"migrated_project_data",
                      "report_root":"reports"}.items():
        raw[key] = str(RUNTIME/role)
    project_root = _validate_root(Path(raw["project_root"]), runtime_drive, "project_root")
    run_root = _validate_root(Path(raw["mapdl_run_root"]), runtime_drive, "mapdl_run_root")
    temp_root = _validate_root(Path(raw["mapdl_temp_root"]), runtime_drive, "mapdl_temp_root")
    cache_root = _validate_root(Path(raw["cache_root"]), runtime_drive, "cache_root")
    general_temp_root = _validate_root(
        Path(raw["project_temp_root"]), runtime_drive, "project_temp_root"
    )
    storage_root = _validate_root(Path(raw["storage_root"]), runtime_drive, "storage_root")
    migrated_root = _validate_root(Path(raw["migrated_project_data_root"]), runtime_drive, "migrated_project_data_root")
    report_root = _validate_root(Path(raw["report_root"]), runtime_drive, "report_root")
    # Validate resolved children against the literal approved root, so a junction
    # cannot silently redirect a controlled directory elsewhere on the workspace volume or C:.
    approved = RUNTIME
    if storage_root != approved or not str(storage_root).isascii() and os.name=="nt":
        raise StoragePolicyError("BLOCKED_UNAPPROVED_RUNTIME_STORAGE", str(storage_root))
    for path, child in ((run_root, "runs"), (temp_root, "tmp"), (cache_root, "cache"),
                        (general_temp_root, "project_temp"), (migrated_root, "migrated_project_data"),
                        (report_root, "reports")):
        if path != approved / child:
            raise StoragePolicyError("BLOCKED_UNAPPROVED_RUNTIME_STORAGE", f"{child}: {path}")
    if "general_temp_root" in raw and _resolved(Path(raw["general_temp_root"])) != general_temp_root:
        raise StoragePolicyError("BLOCKED_INVALID_STORAGE_CONFIG", "conflicting obsolete temp alias")
    results_root = _validate_root(
        Path(raw["permanent_results_root"]), runtime_drive, "permanent_results_root"
    )
    expected_results = _resolved(PROJECT_ROOT / "results")
    if project_root != _resolved(PROJECT_ROOT):
        raise StoragePolicyError(
            "BLOCKED_INVALID_STORAGE_CONFIG",
            f"project_root must be {_resolved(PROJECT_ROOT)}, got {project_root}",
        )
    if results_root != expected_results:
        raise StoragePolicyError(
            "BLOCKED_INVALID_STORAGE_CONFIG",
            f"permanent_results_root must be {expected_results}, got {results_root}",
        )

    thresholds = {key: float(value) for key, value in raw["free_space_gib"].items()}
    required_classes = {"smoke", "standard", "large", "unknown"}
    if set(thresholds) != required_classes or any(value <= 0 for value in thresholds.values()):
        raise StoragePolicyError(
            "BLOCKED_INVALID_STORAGE_CONFIG", "free-space classes are incomplete or non-positive"
        )

    return StoragePaths(
        config_path=selected,
        system_drive=system_drive,
        runtime_drive=runtime_drive,
        project_root=project_root,
        mapdl_run_root=run_root,
        mapdl_temp_root=temp_root,
        cache_root=cache_root,
        general_temp_root=general_temp_root,
        storage_root=storage_root,
        migrated_project_data_root=migrated_root,
        report_root=report_root,
        permanent_results_root=results_root,
        free_space_gib=thresholds,
        largest_observed_working_directory_gib=float(
            raw["historical_basis"]["largest_observed_working_directory_gib"]
        ),
    )


def storage_paths() -> StoragePaths:
    """Return the validated central storage policy."""
    return load_storage_paths()


def configure_process_storage() -> dict[str, str]:
    """Set only this process/children temp and bytecode policy, never Windows settings."""
    from .portable import initialize
    initialize()
    policy = storage_paths()
    policy.project_temp_root.mkdir(parents=True, exist_ok=True)
    environment = {key: str(policy.project_temp_root) for key in ("TEMP", "TMP", "TMPDIR")}
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ.update(environment)
    return environment


def new_run_location(prefix: str, *, create: bool = False) -> Path:
    """Generate a collision-resistant ASCII run directory under the workspace root."""
    if not _SAFE_PREFIX.fullmatch(prefix):
        raise StoragePolicyError(
            "BLOCKED_INVALID_RUN_NAME", f"run prefix must be ASCII-safe: {prefix!r}"
        )
    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%f")
    candidate = storage_paths().mapdl_run_root / f"{prefix}_{stamp}_{uuid.uuid4().hex[:8]}"
    if create:
        candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def _validate_controlled_output(path: Path, run_location: Path, label: str) -> Path:
    resolved = _resolved(path)
    if _drive(resolved) == "C:":
        raise StoragePolicyError("BLOCKED_SYSTEM_DRIVE_STORAGE", f"{label} resolves to {resolved}")
    if not _is_within(resolved, run_location):
        raise StoragePolicyError(
            "BLOCKED_UNAPPROVED_RUNTIME_STORAGE",
            f"{label} must be inside run_location; got {resolved}",
        )
    return resolved


def guard_runtime_storage(
    run_location: str | os.PathLike[str],
    *,
    run_size_class: str = "unknown",
    create: bool = True,
) -> StorageGuardReport:
    """Validate runtime, scratch, cache, results, and free space before launch."""
    policy = storage_paths()
    run_path = _resolved(Path(run_location))
    if _drive(run_path) == policy.system_drive:
        raise StoragePolicyError(
            "BLOCKED_SYSTEM_DRIVE_STORAGE", f"run_location resolves to {run_path}"
        )
    if run_path == policy.mapdl_run_root or _drive(run_path) != policy.runtime_drive or not _is_within(
        run_path, policy.mapdl_run_root
    ):
        raise StoragePolicyError(
            "BLOCKED_UNAPPROVED_RUNTIME_STORAGE",
            f"run_location must be under {policy.mapdl_run_root}; got {run_path}",
        )
    if run_size_class not in policy.free_space_gib:
        raise StoragePolicyError(
            "BLOCKED_UNKNOWN_RUN_SIZE_CLASS", f"unknown run-size class: {run_size_class}"
        )

    temp_dir = policy.mapdl_temp_root / run_path.name
    for label, path, root in (
        ("temporary directory", temp_dir, policy.mapdl_temp_root),
        ("cache root", policy.cache_root, policy.cache_root),
        ("permanent results root", policy.permanent_results_root, policy.permanent_results_root),
    ):
        if _drive(path) == policy.system_drive:
            raise StoragePolicyError("BLOCKED_SYSTEM_DRIVE_STORAGE", f"{label} resolves to {path}")
        if _drive(path) != policy.runtime_drive or not _is_within(path, root):
            raise StoragePolicyError(
                "BLOCKED_UNAPPROVED_RUNTIME_STORAGE", f"{label} resolves to {path}"
            )

    if create:
        policy.mapdl_run_root.mkdir(parents=True, exist_ok=True)
        policy.mapdl_temp_root.mkdir(parents=True, exist_ok=True)
        policy.cache_root.mkdir(parents=True, exist_ok=True)
        policy.general_temp_root.mkdir(parents=True, exist_ok=True)
        run_path.mkdir(parents=True, exist_ok=True)
        temp_dir.mkdir(parents=True, exist_ok=True)

    anchor = policy.mapdl_run_root if policy.mapdl_run_root.exists() else Path(f"{policy.runtime_drive}\\")
    free_gib = shutil.disk_usage(anchor).free / (1024**3)
    minimum_gib = policy.free_space_gib[run_size_class]
    if free_gib < minimum_gib:
        raise StoragePolicyError(
            "BLOCKED_INSUFFICIENT_RUNTIME_SPACE",
            f"{free_gib:.2f} GiB free on {policy.runtime_drive}; "
            f"{run_size_class} gate requires at least {minimum_gib:.2f} GiB",
        )

    return StorageGuardReport(
        status="PASS_STORAGE_GUARD",
        run_location=str(run_path),
        temporary_directory=str(temp_dir),
        cache_root=str(policy.cache_root),
        permanent_results_root=str(policy.permanent_results_root),
        runtime_drive=policy.runtime_drive,
        free_space_gib=free_gib,
        run_size_class=run_size_class,
        minimum_free_space_gib=minimum_gib,
        historical_largest_run_gib=policy.largest_observed_working_directory_gib,
    )


def guarded_launch_mapdl(*args: Any, storage_size_class: str = "unknown", **kwargs: Any) -> Any:
    """Fail-closed replacement for :func:`ansys.mapdl.core.launch_mapdl`."""
    if args:
        raise StoragePolicyError(
            "BLOCKED_IMPLICIT_RUN_LOCATION", "guarded_launch_mapdl requires keyword arguments"
        )
    if "run_location" not in kwargs:
        raise StoragePolicyError(
            "BLOCKED_IMPLICIT_RUN_LOCATION", "run_location must be explicit"
        )
    report = guard_runtime_storage(
        kwargs["run_location"], run_size_class=storage_size_class, create=True
    )
    run_location = Path(report.run_location)
    for key in ("log_apdl", "mapdl_output"):
        if kwargs.get(key):
            kwargs[key] = str(_validate_controlled_output(Path(kwargs[key]), run_location, key))

    temp_env = {
        "TEMP": report.temporary_directory,
        "TMP": report.temporary_directory,
        "TMPDIR": report.temporary_directory,
    }
    child_env = {str(key): str(value) for key, value in kwargs.get("add_env_vars", {}).items()}
    child_env.update(temp_env)
    kwargs["add_env_vars"] = child_env
    # Process-local only: this does not write the registry or global Windows environment.
    os.environ.update(temp_env)

    guard_path = run_location / "storage_guard.json"
    guard_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report.to_dict(), sort_keys=True), flush=True)

    from ansys.mapdl.core import launch_mapdl

    return launch_mapdl(**kwargs)
