"""Bound the DPF child, verify its result and preserve native file sharing."""

from contextlib import closing, contextmanager
import ctypes as C
from ctypes import wintypes as W
import json
import math
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_platform_smp.evidence import Monitor, read_handle, sha
from ansys_simulation_agent.apdl_platform_smp.job import Job


MAX_NODES = 100_000
MAX_HEADER_BYTES = 4096
MAX_PAYLOAD_BYTES = MAX_HEADER_BYTES + MAX_NODES * 16
READER_TIMEOUT_SECONDS = 60
GIB = 1024**3
WORKER = Path(__file__).with_name("reader_worker.py").resolve()


class ReaderLaunch:
    """Use the existing atomic kernel attachment without replacing the solver root."""

    launch = Job.launch

    def __init__(self, job):
        self.k, self.handle, self.root = job.k, job.handle, None
        self.adopt, self.active_pids = job.adopt, job.active_pids
        self.exit_status, self.terminate = job.exit_status, job.terminate


def worker_environment(work, scratch):
    temp = scratch.resolve(strict=True)
    profile = temp / "profile"
    if (not temp.is_relative_to(storage.storage_paths().storage_root)
            or not profile.is_dir() or not str(work).isascii() or not str(temp).isascii()):
        raise RuntimeError("DPF requires its controlled local ASCII work and temporary paths")
    child = {key: value for key, value in os.environ.items()
             if not key.upper().startswith(("PYTHON", "DPF_", "ANSYS_DPF_", "ANSYS_PYTHON"))}
    child.update({key: str(temp) for key in ("TEMP", "TMP", "TMPDIR")})
    child.update({key: str(profile) for key in ("APPDATA", "LOCALAPPDATA", "HOME", "USERPROFILE",
                                               "XDG_CACHE_HOME", "XDG_DATA_HOME",
                                               "WIN_PD_OVERRIDE_LOCAL_APPDATA", "WIN_PD_OVERRIDE_APPDATA")})
    return child


def invoke_reader(monitor, arguments, console, deadline):
    job = monitor.job
    reader = ReaderLaunch(job)
    start = time.monotonic()
    with Job(monitor.caps.get("job_commit_bytes", 3 * GIB)) as child_job, console.open("xb", buffering=0) as stream:
        def attach_read_job():
            attach = child_job.k.AssignProcessToJobObject
            attach.argtypes, attach.restype = (W.HANDLE, W.HANDLE), W.BOOL
            if not attach(child_job.handle, reader.root.handle):
                raise C.WinError(C.get_last_error())
            if not job.includes(reader.root.handle) or not child_job.includes(reader.root.handle):
                raise RuntimeError("The suspended DPF worker is outside the solver's controlled Job hierarchy")
            child_job.sample()
            child_job.root = child_job.members[reader.root.pid]
            monitor.check()

        with monitor.job_lock:
            monitor.check()
            if time.monotonic() >= deadline:
                raise TimeoutError("DPF operation deadline passed before worker creation")
            reader.launch([sys.executable, "-I", "-B", "-X", "utf8", *map(str, arguments)],
                          monitor.work, worker_environment(monitor.work, monitor.scratch), stream,
                          before_resume=attach_read_job)
        while True:
            monitor.check()
            if time.monotonic() >= deadline:
                live = child_job.active_pids()
                remaining = [p.record(None) for p in child_job.members.values() if p.pid in live]
                raise TimeoutError(f"DPF worker PID {reader.root.pid} exceeded its operation deadline; "
                                   f"reader Job still active: {remaining}")
            code = job.exit_status(reader.root.handle)
            if code not in (None, 0):
                # Dispatch failures in archive mode remain diagnosable after staging is removed.
                with console.open("rb") as raw:
                    excerpt = raw.read(2048)
                raise RuntimeError(f"DPF worker PID {reader.root.pid} exited with status 0x{code:08X}; "
                                   f"raw diagnostic prefix from {console.name}: {excerpt!r}")
            if not child_job.sample()["kernel_active_pids"] and code == 0:
                break
            time.sleep(.025)
        exits = child_job.exits(deadline)
        if not exits["all_retained_exit_codes_zero"] or exits["controlled_termination"]:
            raise RuntimeError(f"DPF worker or observed auxiliary process did not exit naturally: {exits}")
    return {**reader.root.record(code), "elapsed_s": time.monotonic() - start, "reader_job_exit": exits}


def parse_payload(raw, *, nodes, elements, native_time, precision_key=0):
    metadata, separator, data = raw.partition(b"\n")
    if not separator or len(metadata) >= MAX_HEADER_BYTES or len(data) != 16 * nodes:
        raise ValueError("Incomplete or excessive DPF worker payload")
    record = json.loads(metadata)
    expected = {"PrecKey": precision_key, "element_result_bits": 64 if precision_key == 0 else 32,
                "nodal_DOF_bits": 64, "nsets": 1,
                "nnod": nodes, "nelm": elements, "result_set": 1, "load_step": 1, "substep": 1,
                "dpf_version": "9.1"}
    if not isinstance(record, dict) or any(type(record.get(k)) is not type(v) or record[k] != v
                                          for k, v in expected.items()):
        raise ValueError("DPF result identity or precision does not match the signed increment")
    actual_time = record.get("native_time_s")
    if (type(actual_time) is not float or not math.isfinite(actual_time)
            or abs(actual_time - native_time) > 4 * math.ulp(native_time)
            or type(record.get("DPF_original_node_order_is_ASCENDING")) is not bool):
        raise ValueError("The DPF payload contains a different result time or invalid node order metadata")
    ids = np.frombuffer(data, dtype="<i8", count=nodes)
    values = np.frombuffer(data, dtype="<f8", count=nodes, offset=8 * nodes)
    if not np.array_equal(ids, np.arange(1, nodes + 1)) or not np.isfinite(values).all():
        raise ValueError("The DPF payload has missing/reordered node IDs or nonfinite values")
    return values, record


def read_protected_result(monitor, path, pin, *, tag, nodes, elements, native_time, deadline, precision_key=0):
    if not 0 < nodes <= MAX_NODES or precision_key not in (0, 1):
        raise ValueError("Unsupported signed DPF mesh extent or native precision")
    clock_limit = min(deadline, time.monotonic() + READER_TIMEOUT_SECONDS)
    payload = monitor.work / f"dpf{tag}.bin"
    console = monitor.work / f"dpf{tag}.raw"
    worker = invoke_reader(monitor, (WORKER, path, payload, precision_key), console, clock_limit)
    proof = monitor.boundary.check(path)
    if proof.identity != tuple(pin["identity"]) or proof.size != pin["bytes"]:
        raise RuntimeError("The protected RTH changed during independent reading")
    with protected_input(monitor.boundary, payload, MAX_PAYLOAD_BYTES) as (handle, info):
        raw, digest = read_handle(monitor.boundary.api, handle, info.size, retain_bytes=True)
        values, metadata = parse_payload(raw, nodes=nodes, elements=elements, native_time=native_time,
                                         precision_key=precision_key)
        data_pin = monitor.publish(payload, "DPF_INDEPENDENT_RESULT", digest, info.identity)
    monitor.check()
    if time.monotonic() >= clock_limit:
        raise TimeoutError("DPF payload verification exceeded its operation deadline")
    return values, {**metadata, "worker": worker, "payload": data_pin, "console": console.name,
                    "RTH_SHA256": pin["sha256"]}


@contextmanager
def protected_input(lease, path, max_bytes):
    from windows_path_guard import key, logical

    api = lease.api
    handle = api.k.CreateFileW(str(path), 0x80000080, 1, None, 3, 0x02200000, None)
    if handle == W.HANDLE(-1).value:
        raise C.WinError(C.get_last_error())
    try:
        proof = api.proof(handle)
        if (path.parent != Path(lease.input) or proof.attributes & 0x410 or proof.links != 1
                or proof.volume != lease.root.volume or key(proof.final) != key(logical(path))
                or not 0 < proof.size <= max_bytes or lease.check(path).identity != proof.identity):
            raise ValueError(f"Invalid protected reader input identity or byte limit: {path}")
        yield handle, proof
        if lease.check(path).identity != proof.identity:
            raise RuntimeError(f"Protected reader input was replaced: {path}")
    finally:
        api.close(handle)


def read_archive(path, digest, *, nodes, elements, native_time, precision_key=0):
    """Use the same protected reader for a signed archived/checkpoint RTH.

    The staging copy keeps original bytes and supports DPF's ASCII path requirement.
    """
    from ansys_simulation_agent.apdl_platform_smp.runner import configure

    configure()
    from windows_path_guard import RootLease

    path = Path(path).absolute()
    stage = storage.storage_paths().project_temp_root.resolve(strict=True)
    caps = {"working_bytes": GIB, "owned_rss_bytes": 2 * GIB}
    if not str(stage).isascii() or not stage.is_relative_to(storage.storage_paths().storage_root):
        raise RuntimeError("Archive read staging is outside the approved ASCII workspace")
    with TemporaryDirectory(prefix="bpr_r2_read_", dir=stage) as directory:
        base = Path(directory)
        work, scratch, evidence = (base / name for name in ("work", "scratch", "evidence"))
        for folder in (work, scratch, evidence):
            folder.mkdir()
        (scratch / "profile").mkdir()
        target = work / "archive.rth"
        with closing(RootLease(path.parent)) as lease, protected_input(lease, path, GIB // 2):
            with path.open("rb") as source, target.open("xb") as out:
                shutil.copyfileobj(source, out)
            if sha(target) != digest:
                raise RuntimeError("The archived source does not match its recorded SHA-256")
        with Job(3 * GIB) as job, closing(Monitor(job, work, scratch, evidence, caps, heartbeat=8)) as monitor:
            monitor.start()
            try:
                pin = monitor.publish(target, "SIGNED_ARCHIVE_RTH", digest)
                values, info = read_protected_result(monitor, target, pin, tag="archive", nodes=nodes,
                                                     elements=elements, native_time=native_time,
                                                     deadline=time.monotonic() + READER_TIMEOUT_SECONDS,
                                                     precision_key=precision_key)
                if not job.exits(time.monotonic() + 2)["all_retained_exit_codes_zero"]:
                    raise RuntimeError("Independent archive reader did not drain naturally")
                return values, info
            finally:
                if job.active_pids():
                    job.terminate()
                if not monitor.stop_monitor():
                    raise RuntimeError("Could not close the independent archive monitor")
