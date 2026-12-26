"""Measure and guard a single Windows Job without running science or writing logs."""

from contextlib import ExitStack, closing
import ctypes as C
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
import shutil
import stat
import struct
import sys
from threading import Event, Thread
import time

if __name__ == "__main__":
    sys.path[:0] = [str(Path(__file__).resolve().parents[2]), sys.argv[2]]

import psutil

from ansys_simulation_agent.apdl_platform_smp.job import Job, WAIT_TIMEOUT, bind_api, checked


POLICY = "WB14_ISOLATED_JOB_RESOURCE_SAMPLING_V1"
FRESH_NS = 8_000_000_000
JOB_QUERY_NS = 2_000_000_000
INTERVAL = .25
CHUNK = 32
MAX_ENTRIES = 4096
MAX_SAMPLES = 8192
SLOT_BYTES = 4096
CONTROL, PHASE, LATEST, FAULT, FIRST = range(5)
HEADER = struct.Struct("<I32s")
CONTROLLED_EXIT = 0xE2000001


class Board:
    """Single writer per slot. Reject torn reads without waiting on the other process."""

    def __init__(self, name):
        self.view = mmap.mmap(-1, (FIRST + MAX_SAMPLES) * SLOT_BYTES, tagname=name)

    def put(self, slot, record):
        payload = json.dumps(record, separators=(",", ":"), allow_nan=False).encode("utf-8")
        if len(payload) > SLOT_BYTES - HEADER.size:
            raise ValueError("Resource message exceeds its slot")
        start = slot * SLOT_BYTES
        self.view[start + HEADER.size:start + HEADER.size + len(payload)] = payload
        self.view[start:start + HEADER.size] = HEADER.pack(len(payload), sha256(payload).digest())

    def get(self, slot):
        start = slot * SLOT_BYTES
        end = start + HEADER.size
        header = self.view[start:end]
        count, digest = HEADER.unpack(header)
        if not 0 < count <= SLOT_BYTES - HEADER.size:
            return None
        payload = self.view[end:end + count]
        if header != self.view[start:end] or sha256(payload).digest() != digest:
            return None
        return json.loads(payload)

    def close(self):
        self.view.close()


class ObservedJob(Job):
    """Retain identities through the same Job sampling implementation as production."""

    def __init__(self, handle):
        self.k = bind_api()
        self.handle = handle
        self.members = {}
        self.peak_sample_rss = 0

    def close(self):
        for member in self.members.values():
            self.k.CloseHandle(member.handle)
        self.members.clear()
        self.k.CloseHandle(self.handle)


def contained_bytes(lease, root, deadline):
    from windows_path_guard import RootLease, contained, logical

    total = entries = 0
    pending = [root]
    while pending:
        directory = pending.pop()
        deadline()
        try:
            opened = RootLease(directory)
        except FileNotFoundError:
            if directory == root:
                raise
            continue
        with closing(opened), os.scandir(directory) as listing:
            if not contained(opened.root.final, logical(root)):
                raise RuntimeError("Controlled scan escaped its signed root")
            while True:
                deadline()
                lease.verify_parent(lease.handle, lease.root)
                opened.verify_parent(opened.handle, opened.root)
                for _ in range(CHUNK):
                    deadline()
                    entry = next(listing, None)
                    if entry is None:
                        break
                    entries += 1
                    if entries > MAX_ENTRIES:
                        raise RuntimeError("Controlled scan exceeded its signed per-root entry budget")
                    try:
                        listed = entry.stat(follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    if listed.st_file_attributes & 0x400:
                        raise RuntimeError("Reparse point in controlled scan")
                    if stat.S_ISDIR(listed.st_mode):
                        pending.append(Path(entry.path))
                        continue
                    if not stat.S_ISREG(listed.st_mode):
                        raise RuntimeError("Unsupported file in controlled scan")
                    total += listed.st_size
                    deadline()
                    try:
                        actual = os.lstat(entry.path)
                    except FileNotFoundError:
                        continue
                    if actual.st_nlink != 1 or actual.st_file_attributes & 0x400 or not stat.S_ISREG(actual.st_mode):
                        raise RuntimeError("Multi-link, redirected or nonregular controlled file")
                    total += max(0, actual.st_size - listed.st_size)
                if entry is None:
                    break
    return total, entries


def acquire(board, job, control, stop):
    from windows_path_guard import RootLease

    roots = {role: Path(control[role]) for role in ("work", "scratch", "evidence")}
    caps = control["caps"]
    sequence = 0
    previous = control["first_started_ns"]
    board.put(PHASE, {"seq": 1, "phase": "open_roots", "phase_started_ns": time.monotonic_ns()})
    with ExitStack() as scope:
        leases = {role: scope.enter_context(closing(RootLease(path))) for role, path in roots.items()}
        while not stop.is_set():
            started = time.monotonic_ns()
            phases = {}

            def budget():
                if stop.is_set() or time.monotonic_ns() - previous >= FRESH_NS:
                    raise TimeoutError("No fresh completed resource sample")

            def phase(name, operation):
                begin = time.monotonic_ns()
                board.put(PHASE, {"seq": sequence + 1, "sample_started_ns": started, "phase": name,
                                  "phase_started_ns": begin, "finished_phases": phases})
                budget()
                answer = operation()
                end = time.monotonic_ns()
                if name == "job_query" and end - begin >= JOB_QUERY_NS:
                    raise TimeoutError("Job RSS query exceeded the approved operation deadline")
                budget()
                phases[name] = [begin, end]
                return answer

            actual_job = phase("job_query", job.sample)
            sampler_rss = phase("sampler_rss", lambda: psutil.Process().memory_info().rss)
            if actual_job["owned_rss_bytes"] + sampler_rss > caps["owned_rss_bytes"]:
                raise RuntimeError("The aggregate Job and sampler RSS limit was exceeded")
            used = 0
            inventory = {}
            for role, root in roots.items():
                size, count = phase("scan_" + role, lambda: contained_bytes(leases[role], root, budget))
                used += size
                inventory[role] = count
                if used > caps["working_bytes"]:
                    raise RuntimeError("The controlled work-data limit was exceeded")
            free = phase("disk_free", lambda: shutil.disk_usage(roots["work"]).free)
            available = phase("host_ram", lambda: psutil.virtual_memory().available)
            if free < control["min_disk"] or available < control["min_ram"]:
                raise RuntimeError("Host RAM or G drive free-space reserve was breached")
            finished = time.monotonic_ns()
            budget()
            sequence += 1
            if sequence > MAX_SAMPLES:
                raise RuntimeError("Signed resource trace capacity was exceeded")
            row = {**actual_job, "sampler_rss_bytes": sampler_rss, "work_and_evidence_bytes": used,
                   "volume_free_bytes": free, "available_RAM_bytes": available, "seq": sequence,
                   "sampler_pid": os.getpid(), "sample_started_ns": started, "sample_finished_ns": finished,
                   "sample_monotonic_s": finished / 1e9, "resource_snapshot_seconds": (finished - started) / 1e9,
                   "phases_ns": phases, "scanned_entries": inventory}
            board.put(FIRST + sequence - 1, row)
            board.put(LATEST, row)
            board.put(PHASE, {"seq": sequence, "phase": "between_samples", "phase_started_ns": finished})
            previous = started
            stop.wait(INTERVAL)


def supervise(board, control):
    """The watchdog has no filesystem calls on its live fault path."""
    controller = control["controller_handle"]
    job = ObservedJob(control["job_handle"])
    stop = Event()
    errors = []

    def sample():
        try:
            acquire(board, job, control, stop)
        except BaseException as exc:
            if not stop.is_set():
                errors.append(f"{type(exc).__name__}: {exc}")

    thread = Thread(target=sample, name="win32-structural-resource-acquisition", daemon=True)
    thread.start()
    state = control
    failure = None
    recent = None
    while True:
        state = board.get(CONTROL) or state
        now = time.monotonic_ns()
        recent = board.get(LATEST) or recent
        active_phase = board.get(PHASE) or {}
        oldest = recent["sample_started_ns"] if recent else control["first_started_ns"]
        if job.k.WaitForSingleObject(controller, 0) != WAIT_TIMEOUT:
            failure = "Native controller handle signalled or could not be checked"
        elif errors:
            failure = errors[0]
        elif now - oldest >= FRESH_NS:
            failure = "No fresh completed resource sample"
        elif active_phase.get("phase") == "job_query" and now - active_phase["phase_started_ns"] >= JOB_QUERY_NS:
            failure = "Job RSS query exceeded the approved operation deadline"
        elif state["launched_ns"] is not None and now - state["launched_ns"] > control["caps"]["wall_seconds"] * 1e9:
            failure = "The authorized native wall-clock limit expired"
        if failure or state["stop"]:
            break
        time.sleep(.02)

    stop.set()
    if state["stop"] and not failure:
        # A STOP is only sent by the controller after the native Job is done.
        # Closing the duplicate below cannot prolong the native tree's lifetime.
        thread.join(timeout=1.0)
        if not thread.is_alive():
            job.close()
            job.k.CloseHandle(controller)
            return 0
        failure = "Resource acquisition did not stop within its close deadline"
    requested = time.monotonic_ns()
    details = {"error": failure, "observed_ns": requested, "last_sample": recent,
               "in_progress": board.get(PHASE), "termination_requested_ns": None}
    board.put(FAULT, details)
    if job.k.TerminateJobObject(job.handle, CONTROLLED_EXIT):
        details["termination_requested_ns"] = requested
    else:
        details["termination_winerror"] = C.get_last_error()
    board.put(FAULT, details)
    # A stuck Win32 call in the sampling thread is allowed to die with this process.
    return 2


def worker_main(board_name):
    from ansys_simulation_agent.apdl_platform_smp.runner import PATH_GUARD

    sys.path.insert(0, str(PATH_GUARD))
    with closing(Board(board_name)) as board:
        control = board.get(CONTROL)
        if (not control or control["sampler_pid"] != os.getpid() or control["policy"] != POLICY
                or control["caps"]["sample_freshness_seconds"] != 8):
            raise RuntimeError("Unproved Windows sampler identity or signed limits")
        return supervise(board, control)


if __name__ == "__main__":
    sys.exit(worker_main(sys.argv[1]))
