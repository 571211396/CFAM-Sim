"""Confirm termination with retained process objects as well as Job accounting."""

import threading
import time

from ansys_simulation_agent.apdl_platform_smp.job import (
    Accounting, ExtendedLimits, Job, JobBasicAccounting, JobExtendedLimits,
)


CONTROLLED_EXIT_CODE = 0xE2000001
EXIT_CONFIRM_SECONDS = 3.0


class TrackedJob(Job):
    def __init__(self, commit_bytes):
        self.termination_requested_ns = None
        self._termination_lock = threading.Lock()
        self.launch_created_pid = None
        self._creating_on_thread = None
        super().__init__(commit_bytes)

    def launch(self,*args,**kwargs):
        self._creating_on_thread = threading.get_ident()
        try:
            super().launch(*args,**kwargs)
        finally:
            self._creating_on_thread = None

    def adopt(self,handle,expected_pid):
        if threading.get_ident() == self._creating_on_thread:
            # Job.launch has received a real PROCINFO after CreateProcessW.
            self.launch_created_pid = expected_pid
        return super().adopt(handle,expected_pid)

    def terminate(self):
        with self._termination_lock:
            if self.termination_requested_ns is None:
                self.termination_requested_ns = time.monotonic_ns()
            super().terminate()

    def exits(self, deadline, *, check=None):
        """Poll both signals to the same deadline. Preserve a partial receipt on timeout."""
        history = []
        observed = None
        investigation_error = None
        agreement = False
        active, total, over_limit = None, None, None
        pids, statuses = None, []
        while True:
            if check:
                check()
            try:
                account = self.query(JobBasicAccounting, Accounting)
                active, total, over_limit = account.active, account.total, account.terminated
                pids = self.active_pids()
                self._sample_members(pids)
                statuses = []
                for member in tuple(self.members.values()):
                    if self.identity(member.handle) != (member.pid, member.created_filetime):
                        raise RuntimeError(f"Retained Job process identity changed for PID {member.pid}")
                    code = self.exit_status(member.handle)
                    disposition = ("UNPROVEN" if code is None else
                                   "CONTROLLED_TERMINATION" if code == CONTROLLED_EXIT_CODE else
                                   "SIGNALLED_EXIT_ZERO" if code == 0 else "SIGNALLED_EXIT_NONZERO")
                    statuses.append({**member.record(code), "process_signal_confirmed": code is not None,
                                     "exit_disposition": disposition})
                pending = tuple(row["pid"] for row in statuses if not row["process_signal_confirmed"])
                state = (active, total, tuple(sorted(pids)), pending)
                if state != observed:
                    history.append({"monotonic_ns": time.monotonic_ns(), "kernel_active_count": active,
                                    "kernel_member_total": total, "listed_active_pids": state[2],
                                    "nonsignalled_retained_pids": pending})
                    observed = state
                if active == 0 and not pids and not pending:
                    self.escape_check()
                    # Recheck accounting after reading signals. Only agree on a quiescent Job.
                    again = self.query(JobBasicAccounting, Accounting)
                    if not self.active_pids() and again.active == 0 and again.total == total:
                        agreement = True
                        break
            except (OSError, RuntimeError) as exc:
                investigation_error = str(exc)
                break
            if time.monotonic() >= deadline:
                break
            time.sleep(max(0., min(.025, deadline-time.monotonic())))

        known = sum(row["process_signal_confirmed"] for row in statuses)
        missed = None if total is None else total-len(statuses)
        if missed is not None and missed < 0:
            investigation_error = "Kernel Job totals conflict with retained identities"
        quiescent = investigation_error is None and agreement and known == len(statuses)
        complete = quiescent and missed == 0
        try:
            commit = self.query(JobExtendedLimits, ExtendedLimits).peak_job_memory
        except OSError as exc:
            investigation_error = str(exc)
            commit = None
            complete = quiescent = False
        forced = self.terminated or any(row["exit_code"] == CONTROLLED_EXIT_CODE for row in statuses)
        return {"kernel_member_total": total, "kernel_active_count": active,
                "kernel_terminated_for_limit_count": over_limit, "members": statuses,
                "unobserved_short_lived_members": missed, "all_kernel_member_exit_codes_proven": complete,
                "all_retained_exit_codes_zero": quiescent and bool(statuses) and all(
                    row["exit_code"] == 0 for row in statuses),
                "controlled_termination": forced, "termination_requested_monotonic_ns": self.termination_requested_ns,
                "nature": "CONTROLLED_TERMINATION" if forced else
                          "OBSERVED_NATURAL_EXIT" if complete else "EXIT_NOT_FULLY_PROVEN",
                "job_drained_and_retained_processes_signalled": quiescent,
                "inspection_error": investigation_error, "member_count_changes": history,
                "kernel_job_commit_peak_bytes": commit, "peak_observed_job_rss_bytes": self.peak_sample_rss,
                "controller_in_preexisting_job": self.parent_in_job,
                "external_service_relationship": "NOT_PROVEN", "MPI_Finalize": "NOT_APPLICABLE_FOR_SMP"}
