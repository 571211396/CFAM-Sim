"""Observe production Job exits without blocking the resource sampler."""

from collections import deque
import ctypes as C
from ctypes import wintypes as W
import ntpath
import threading
import time

from ansys_simulation_agent.apdl_bpr_r3.job_exit import EXIT_CONFIRM_SECONDS, TrackedJob
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.job import (
    PROCESS_QUERY_LIMITED_INFORMATION, SIZE, SYNCHRONIZE, WAIT_TIMEOUT, checked,
)
from ansys_simulation_agent.apdl_platform_smp.surface import need


POLICY = "SMP_PRODUCTION_VERIFIED_LATE_LICENSE_DRAIN_V1"
LICENSE_EXIT_SECONDS = 30.0
SOLVER = smp.EXE.with_name("ANSYS.exe")
CLIENTS = tuple(smp.EXE.parents[3] / "licensingclient/winx64" / name
                for name in ("ansyscl.exe", "ansysli_util.exe"))
JOB_COMPLETION_PORT = 7
NEW_PROCESS, EXIT_PROCESS, ABNORMAL_EXIT_PROCESS, ACTIVE_PROCESS_ZERO = 6, 7, 8, 4


class CompletionAssociation(C.Structure):
    _fields_ = [("key", W.LPVOID), ("port", W.HANDLE)]


def image_key(path):
    return ntpath.normcase(ntpath.normpath(str(path))) if path is not None else None


def identity(member):
    return member["pid"], member["creation_FILETIME"], image_key(member["image"])


def exited_zero(member):
    return member["process_signal_confirmed"] is True and type(member["exit_code"]) is int and member["exit_code"] == 0


def job_drained(record):
    return (record["kernel_active_count"] == record["kernel_terminated_for_limit_count"] == 0
            and record["job_drained_and_retained_processes_signalled"] is True
            and not record["controlled_termination"] and record["inspection_error"] is None)


class ProductionJob(TrackedJob):
    """Keep process handles from NEW_PROCESS notifications and regular RSS snapshots."""

    def __init__(self, commit_bytes):
        self._members_lock = threading.RLock()
        self._notification_stop = threading.Event()
        self._notification_thread = None
        self._port = None
        self._events = deque(maxlen=4096)
        self._event_count = 0
        self._notification_error = None
        super().__init__(commit_bytes)
        try:
            create = self.k.CreateIoCompletionPort
            create.argtypes = (W.HANDLE, W.HANDLE, SIZE, W.DWORD)
            create.restype = W.HANDLE
            self._port = checked(create(W.HANDLE(-1).value, None, 0, 1))
            get = self.k.GetQueuedCompletionStatus
            get.argtypes = (W.HANDLE, C.POINTER(W.DWORD), C.POINTER(SIZE),
                            C.POINTER(W.LPVOID), W.DWORD)
            get.restype = W.BOOL
            association = CompletionAssociation(1, self._port)
            checked(self.k.SetInformationJobObject(
                self.handle, JOB_COMPLETION_PORT, C.byref(association), C.sizeof(association)))
            self._notification_thread = threading.Thread(
                target=self._read_notifications, name="production-job-notifications", daemon=True)
            self._notification_thread.start()
        except BaseException:
            self.close()
            raise

    def adopt(self, handle, expected_pid):
        with self._members_lock:
            held = self.members.get(expected_pid)
            if held is None:
                return super().adopt(handle, expected_pid)
            need(self.identity(handle) == (held.pid, held.created_filetime) and self.includes(handle),
                 "A second Job handle does not prove the same process identity")
            if held.handle == handle:
                return held
            # A notification can retain a query-only handle while the child is suspended.
            # Keep the original CreateProcess handle for the DPF nested Job attachment.
            launched = super().adopt(handle, expected_pid)
            checked(self.k.CloseHandle(held.handle))
            return launched

    def _sample_members(self, active):
        with self._members_lock:
            return super()._sample_members(active)

    def _retain_notification(self, pid):
        held = self.members.get(pid)
        if held is not None:
            return held, None
        handle = self.k.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, False, pid)
        if not handle:
            return None, C.get_last_error()
        try:
            if not self.includes(handle) or self.identity(handle)[0] != pid:
                return None, None
            held = self.adopt(handle, pid)
            handle = None
            return held, None
        finally:
            if handle:
                self.k.CloseHandle(handle)

    def _read_notifications(self):
        try:
            while not self._notification_stop.is_set():
                message, key, payload = W.DWORD(), SIZE(), W.LPVOID()
                result = self.k.GetQueuedCompletionStatus(
                    self._port, C.byref(message), C.byref(key), C.byref(payload), 50)
                if not result:
                    if C.get_last_error() == WAIT_TIMEOUT:
                        continue
                    raise C.WinError(C.get_last_error())
                if key.value != 1:
                    raise RuntimeError("Unexpected completion port key")
                pid = payload.value
                event = {"monotonic_ns": time.monotonic_ns(), "message": message.value, "pid": pid}
                with self._members_lock:
                    if pid and message.value in (NEW_PROCESS, EXIT_PROCESS, ABNORMAL_EXIT_PROCESS):
                        held, error = self._retain_notification(pid)
                        event["winerror"] = error
                        if held is not None:
                            event["retained"] = held.record(self.exit_status(held.handle))
                    self._event_count += 1
                    self._events.append(event)
        except (OSError, RuntimeError) as exc:
            self._notification_error = str(exc)

    def notifications(self):
        with self._members_lock:
            return {"advisory_only": True, "total_received": self._event_count,
                    "older_records_omitted": self._event_count-len(self._events),
                    "notification_error": self._notification_error, "events": list(self._events)}

    def close(self):
        self._notification_stop.set()
        if self._notification_thread is not None and self._notification_thread.ident is not None:
            self._notification_thread.join(1.0)
        try:
            if self._port:
                self.k.CloseHandle(self._port)
                self._port = None
        finally:
            super().close()

    def snapshot_exits(self):
        # The inherited method takes one observation with an already due deadline.
        # Its successful drain still requires both kernel accounting and held signals.
        with self._members_lock:
            return super().exits(time.monotonic())

    def exits(self, deadline, *, check=None):
        return self.wait_exits(deadline, check=check)

    def wait_exits(self, deadline, *, check=None, lock=None, extra_wait_images=(),
                   short_deadline=None, required_images=()):
        from contextlib import nullcontext

        begin = time.monotonic_ns()
        changes = []
        states = set()
        first_signal = {}
        required = {image_key(path) for path in required_images}
        grace = {image_key(path) for path in extra_wait_images}
        outcome = "DEADLINE_REACHED"
        while True:
            if check:
                check()
            with lock if lock is not None else nullcontext():
                record = self.snapshot_exits()
            observed = time.monotonic_ns()
            for change in record["member_count_changes"]:
                state = (change["kernel_active_count"], change["kernel_member_total"],
                         tuple(change["listed_active_pids"]), tuple(change["nonsignalled_retained_pids"]))
                if not changes or state != changes[-1][0]:
                    changes.append((state, change))
            for member in record["members"]:
                if member["process_signal_confirmed"]:
                    first_signal.setdefault(identity(member), observed)
            member_images = {image_key(member["image"]): member for member in record["members"]}
            now = time.monotonic()
            if record["inspection_error"] or record["kernel_terminated_for_limit_count"]:
                outcome = "INSPECTION_OR_RESOURCE_FAILURE"
                break
            if required and required <= member_images.keys() and now <= deadline and all(
                    exited_zero(member_images[key]) for key in required):
                outcome = "REQUIRED_CORE_EXIT_CONFIRMED"
                break
            if not required and record["job_drained_and_retained_processes_signalled"] and now <= deadline:
                outcome = "JOB_DRAIN_CONFIRMED"
                break
            if now >= deadline:
                break
            if short_deadline is not None and now >= short_deadline:
                pending = [member for member in record["members"] if not member["process_signal_confirmed"]]
                pending_ids = {member["pid"] for member in pending}
                listed = set(changes[-1][1]["listed_active_pids"]) if changes else set()
                finishing = bool(states and not pending and not listed)
                if not finishing and (not pending or any(image_key(member["image"]) not in grace for member in pending)
                                      or not listed <= pending_ids or record["kernel_active_count"] > len(pending)):
                    outcome = "UNRESOLVED_NONLICENSE_PROCESS"
                    break
                states.update(pending_ids)
            time.sleep(max(0., min(.05, deadline-now)))
        record["member_count_changes"] = [item for _, item in changes]
        record["bounded_exit_observation"] = {
            "started_monotonic_ns": begin, "finished_monotonic_ns": time.monotonic_ns(),
            "last_kernel_observation_monotonic_ns": observed,
            "deadline_monotonic_s": deadline, "regular_deadline_monotonic_s": short_deadline,
            "outcome": outcome, "license_grace_pids": sorted(states),
            "first_observed_signals": [
                {"pid": pid, "creation_FILETIME": creation, "image_key": image, "monotonic_ns": seen}
                for (pid, creation, image), seen in first_signal.items()],
        }
        if outcome not in ("JOB_DRAIN_CONFIRMED", "REQUIRED_CORE_EXIT_CONFIRMED"):
            record["job_drained_and_retained_processes_signalled"] = False
            record["all_retained_exit_codes_zero"] = record["all_kernel_member_exit_codes_proven"] = False
            if not record["controlled_termination"]:
                record["nature"] = "EXIT_NOT_FULLY_PROVEN"
        return record


def core_members(job_record, launcher, solver, expected_launcher=None):
    launcher, solver = image_key(launcher), image_key(solver)
    groups = [[member for member in job_record["members"] if image_key(member["image"]) == image]
              for image in (launcher, solver)]
    need(all(len(group) == 1 and exited_zero(group[0]) for group in groups),
         "Both the MAPDL launcher and its solver require separately proved zero exit codes")
    cores = [group[0] for group in groups]
    need(cores[0]["creation_FILETIME"] < cores[1]["creation_FILETIME"]
         and (expected_launcher is None or identity(cores[0]) == identity(expected_launcher)),
         "The signed MAPDL roles do not match the retained launcher and solver identity")
    return cores


def close_native_job(job, worker, monitor, evidence, caps, failures):
    core = job.wait_exits(time.monotonic()+EXIT_CONFIRM_SECONDS,
                          check=monitor.check, lock=monitor.job_lock, required_images=(smp.EXE, SOLVER))
    need(core["bounded_exit_observation"]["outcome"] == "REQUIRED_CORE_EXIT_CONFIRMED",
         "MAPDL core did not prove a natural stop within its original deadline")
    cores = core_members(core, smp.EXE, SOLVER, job.root.record(None))
    evidence.write_json("MAPDL_CORE_EXIT.json",
                        {"members": cores, "observation": core["bounded_exit_observation"]})
    monitor.lifecycle_event("MAPDL_CORE_EXIT_CONFIRMED", members=cores)
    dpf = worker.shutdown()
    evidence.write_json("DPF_NATURAL_SHUTDOWN.json", dpf)
    need(job_drained(dpf["exit"]) and dpf["exit"]["all_retained_exit_codes_zero"],
         "The DPF Job did not prove it drained safely")
    begin = time.monotonic()
    record = job.wait_exits(begin+caps["job_exit_confirm_seconds"], check=monitor.check, lock=monitor.job_lock,
                            extra_wait_images=CLIENTS, short_deadline=begin+EXIT_CONFIRM_SECONDS)
    problem = not job_drained(record) or not record["all_retained_exit_codes_zero"]
    if problem:
        evidence.write_json("JOB_CLOSEOUT_BEFORE_CLEANUP.json", {**record, "notifications": job.notifications()})
        failures["engineering_shutdown"] = record["bounded_exit_observation"]["outcome"]
        if job.active_pids():
            job.terminate()
            record = job.wait_exits(time.monotonic()+EXIT_CONFIRM_SECONDS,
                                    check=monitor.check, lock=monitor.job_lock)
    record["license_client_members"] = [member for member in record["members"]
                                        if image_key(member["image"]) in {image_key(path) for path in CLIENTS}]
    record["notifications"] = job.notifications()
    monitor.lifecycle_event("PRODUCTION_JOB_CLOSEOUT_OBSERVED", active=record["kernel_active_count"],
                            outcome=record["bounded_exit_observation"]["outcome"])
    return record
