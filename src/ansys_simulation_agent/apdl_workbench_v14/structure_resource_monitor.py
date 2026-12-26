"""Controller binding for the isolated structural resource watchdog."""

import ctypes as C
from ctypes import wintypes as W
import json
import os
from pathlib import Path
import sys
import sysconfig
from threading import Event, Thread
import time
from uuid import uuid4

from ansys_simulation_agent.apdl_platform_phase2.native import TimedMonitor
from ansys_simulation_agent.apdl_platform_smp.evidence import write_json
from ansys_simulation_agent.apdl_platform_smp.job import Job, SYNCHRONIZE, checked

from . import resource_sampler as ipc


SAMPLER_COMMIT_BYTES = 512 << 20
JOB_QUERY_TERMINATE = 0x0004 | 0x0008
WORKER = Path(ipc.__file__).resolve()


def duplicate(k, handle, child, access):
    call = k.DuplicateHandle
    call.argtypes = (W.HANDLE, W.HANDLE, W.HANDLE, C.POINTER(W.HANDLE), W.DWORD, W.BOOL, W.DWORD)
    call.restype = W.BOOL
    copy = W.HANDLE()
    checked(call(k.GetCurrentProcess(), handle, child, C.byref(copy), access, False, 0))
    return copy.value


class StructureResourceMonitor(TimedMonitor):
    """Leave publication, ACK and geometric protections in the original controller."""

    worker = WORKER

    def __init__(self, job, work, scratch, evidence, caps, *, heartbeat):
        if heartbeat != 8 or caps["sample_freshness_seconds"] != 8:
            raise ValueError("The structural sampler requires its signed eight-second resource gate")
        self._board = self._group = self._control = self._logging = None
        self._finished = None
        self._trace_stop = Event()
        self._trace_error = None
        self._written = 0
        self._launched = None
        super().__init__(job, work, scratch, evidence, caps, heartbeat=heartbeat)

    @property
    def launched(self):
        return self._launched

    @launched.setter
    def launched(self, value):
        self._launched = value
        if self._control is not None:
            self._control["launched_ns"] = None if value is None else round(value * 1e9)
            self._board.put(ipc.CONTROL, self._control)

    def start(self):
        if self._board is not None:
            raise RuntimeError("The resource sampler can only be started once")
        name = "Local\\WB14Resource_" + uuid4().hex
        self._board = ipc.Board(name)
        self._group = Job(SAMPLER_COMMIT_BYTES)
        t0 = time.monotonic_ns()

        def attach():
            k = self._group.k
            member = self._group.root
            if self.job.includes(member.handle) or not self._group.includes(member.handle):
                raise RuntimeError("The resource sampler is not isolated from the solver Job")
            self._control = {"policy": ipc.POLICY, "first_started_ns": t0, "launched_ns": None, "stop": False,
                             "controller_handle": duplicate(k, k.GetCurrentProcess(), member.handle, SYNCHRONIZE),
                             "job_handle": duplicate(k, self.job.handle, member.handle, JOB_QUERY_TERMINATE),
                             "sampler_pid": member.pid, "caps": self.caps, "min_disk": self.min_disk,
                             "min_ram": self.min_ram, "work": str(self.work), "scratch": str(self.scratch),
                             "evidence": str(self.evidence)}
            self._board.put(ipc.CONTROL, self._control)

        argv = [str(Path(sys._base_executable).resolve()), "-I", "-B", "-X", "utf8", str(self.worker),
                name, sysconfig.get_path("purelib")]
        with (self.evidence / "resource_sampler.raw").open("xb", buffering=0) as console:
            self._group.launch(argv, self.work, dict(os.environ), console, before_resume=attach)
        self._logging = Thread(target=self._trace_writer, name="resource-evidence-durability", daemon=True)
        self._logging.start()
        while self._board.get(ipc.LATEST) is None and time.monotonic_ns() - t0 < ipc.FRESH_NS:
            if self._remote_fault() or self._exit_status() is not None:
                break
            time.sleep(.025)
        self.check()
        self.ready.set()
        self.lifecycle_event("ISOLATED_RESOURCE_SAMPLER_READY", sampler_pid=self._group.root.pid,
                             sampler_policy=ipc.POLICY, signed_freshness_s=8)

    def _exit_status(self):
        member = self._group.root if self._group else None
        return self._group.exit_status(member.handle) if member else None

    def _remote_fault(self):
        return self._board.get(ipc.FAULT) if self._board else None

    def _trace_writer(self):
        try:
            while True:
                latest = self._board.get(ipc.LATEST)
                if latest:
                    for index in range(self._written + 1, latest["seq"] + 1):
                        row = self._board.get(ipc.FIRST + index - 1)
                        if row is None or row["seq"] != index:
                            raise RuntimeError("Resource sample journal contains a gap")
                        self.resource_stream.write(json.dumps(row, allow_nan=False) + "\n")
                        self._written = index
                        self.peak_bytes = max(self.peak_bytes, row["work_and_evidence_bytes"])
                        self.job.peak_sample_rss = max(self.job.peak_sample_rss, row["owned_rss_bytes"])
                    self.resource_stream.flush()
                if self._trace_stop.wait(.1):
                    # STOP is signalled after the producer has exited. Drain any final record.
                    final = self._board.get(ipc.LATEST)
                    if final is None or final["seq"] == self._written:
                        return
        except BaseException as exc:
            self._trace_error = f"{type(exc).__name__}: {exc}"

    def _remember(self, details):
        if details:
            self.fault = self.fault or details["error"]
            stamp = details.get("termination_requested_ns")
            if stamp is not None and (self.job.termination_requested_ns is None or stamp < self.job.termination_requested_ns):
                self.job.termination_requested_ns = stamp

    def _abort(self, error):
        self.fault = self.fault or error
        if self.job.active_pids():
            self.job.terminate()
        raise RuntimeError(self.fault)

    def check(self):
        self._remember(self._remote_fault())
        if self.fault or self._trace_error:
            self._abort(self.fault or self._trace_error)
        if not self._control or self._exit_status() is not None:
            self._abort("Isolated resource sampler is no longer available")
        value = self._board.get(ipc.LATEST)
        if value and (self.latest is None or value["seq"] > self.latest["seq"]):
            self.latest = value
        row = self.latest
        now = time.monotonic_ns()
        if (not row or row["sampler_pid"] != self._control["sampler_pid"] or
                not row["sample_started_ns"] <= row["sample_finished_ns"] <= now or
                now - row["sample_started_ns"] >= ipc.FRESH_NS):
            self._abort("No fresh completed isolated resource sample")
        if (row["owned_rss_bytes"] + row["sampler_rss_bytes"] > self.caps["owned_rss_bytes"] or
                row["work_and_evidence_bytes"] > self.caps["working_bytes"] or
                row["available_RAM_bytes"] < self.min_ram or row["volume_free_bytes"] < self.min_disk):
            self._abort("Signed structural resource limits were breached")
        if self.launched is not None and time.monotonic() - self.launched > self.caps["wall_seconds"]:
            self._abort("The authorized native wall-clock limit expired")
        self.last = row["sample_started_ns"] / 1e9

    def stop_monitor(self):
        if self._finished is not None:
            return self._finished
        requested_stop = False
        if self._control and self._exit_status() is None:
            if self.job.active_pids():
                # Fault/exception unwinding can reach here while signalled descendants drain.
                self.job.terminate()
                self.fault = self.fault or "Resource sampler closed with active native Job members"
            self._control["stop"] = True
            self._board.put(ipc.CONTROL, self._control)
            requested_stop = True
        deadline = time.monotonic() + 2.
        while self._control and self._exit_status() is None and time.monotonic() < deadline:
            time.sleep(.025)
        if self._control and self._exit_status() is None:
            self._group.terminate()
            self.fault = self.fault or "Isolated resource sampler failed to exit in its close window"
            self._finished = False
        else:
            self._finished = bool(self._control)
        details = self._remote_fault()
        self._remember(details)
        exit_code = self._exit_status()
        if self._control and details is None and (not requested_stop or exit_code != 0):
            self.fault = self.fault or "The isolated resource sampler has no proved normal exit"
            self._finished = False
        if self._logging:
            self._trace_stop.set()
            self._logging.join(timeout=2.)
            self._finished = self._finished and not self._logging.is_alive() and self._trace_error is None
        if self._control:
            write_json(self.evidence / "RESOURCE_SAMPLER_CLOSEOUT.json", {
                "sampler_policy": ipc.POLICY, "pid": self._control["sampler_pid"],
                "process_exit_code": exit_code, "complete_samples_written": self._written,
                "logger_error": self._trace_error, "controller_fault": self.fault, "watchdog_fault": details,
                "last_phase": self._board.get(ipc.PHASE), "monitor_closed": self._finished})
        return self._finished

    def close(self):
        try:
            self.stop_monitor()
        finally:
            if self._group:
                self._group.close()
            if self._board and not (self._logging and self._logging.is_alive()):
                self._board.close()
            super().close()
