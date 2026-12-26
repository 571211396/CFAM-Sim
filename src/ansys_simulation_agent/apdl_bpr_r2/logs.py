"""Incrementally classify raw Batch-SMP diagnostics without rewriting them."""

import ctypes as C
from ctypes import wintypes as W
from dataclasses import dataclass, field
import hashlib
import os
import re
import shutil
import time

from ansys_simulation_agent.apdl_platform.native_messages import COMPLETED, EOF, RAW_BLOCKERS, WARNING_TOKEN
from ansys_simulation_agent.apdl_platform_smp.evidence import read_handle, sha


LOG_CAP_BYTES = 512 * 1024**2
CHUNK_BYTES = 128 * 1024
MAX_LINE_BYTES = 1024**2
MAX_PENDING_BYTES = 4 * 1024**2
SCAN_QUANTUM = 2 * 1024**2
MAX_FINDINGS = 128
ERROR_TOTAL = re.compile(rb"NUMBER OF ERROR MESSAGES ENCOUNTERED\s*=\s*([0-9]+)", re.I)
WARNING_TOTAL = re.compile(rb"NUMBER OF WARNING MESSAGES ENCOUNTERED\s*=\s*([0-9]+)", re.I)


@dataclass
class Capture:
    identity: tuple
    size: int = 0
    offset: int = 0
    pending: bytes = b""
    raw_tail: bytes = b""
    digest: object = field(default_factory=hashlib.sha256)


class StreamingLogs:
    def __init__(self, work, cap, steps):
        self.work, self.cap = work, cap
        self.max_files = 5 * steps + 64
        self.captures = {}
        self.pending_bytes = 0
        self.next_discovery = 0.
        self.errors, self.unknown, self.incomplete = [], [], []
        self.hard_count = self.unknown_count = self.warning_count = self.warning_totals = 0
        self.completed = 0
        self.eof = False
        self.peak_pending = 0
        self.peak_raw = 0
        self.observed_sizes = {}

    @staticmethod
    def raw_log(name):
        return name.casefold().endswith((".out", ".err", ".log", ".mntr", ".raw"))

    def discover(self):
        present = {}
        with os.scandir(self.work) as scan:
            for entry in scan:
                if self.raw_log(entry.name):
                    info = entry.stat(follow_symlinks=False)
                    if not entry.is_file(follow_symlinks=False) or info.st_file_attributes & 0x400:
                        raise RuntimeError(f"Invalid raw log object: {entry.name}")
                    present[entry.name] = info.st_size
        if self.captures.keys() - present.keys() or self.observed_sizes.keys() - present.keys():
            raise RuntimeError("A previously observed raw diagnostic file disappeared")
        total = sum(present.values())
        if len(present) > self.max_files or total > self.cap:
            raise RuntimeError("Raw diagnostic file count or storage budget was exceeded")
        self.peak_raw = max(self.peak_raw, total)
        for name, size in present.items():
            if size < self.observed_sizes.get(name, 0):
                raise RuntimeError(f"Raw diagnostic was truncated: {name}")
        self.observed_sizes = present

    def line(self, name, offset, line, *, complete):
        raw_match = RAW_BLOCKERS.search(line)
        total_match = ERROR_TOTAL.search(line)
        if raw_match or (total_match and int(total_match[1]) != 0):
            self.hard_count += 1
            if len(self.errors) < MAX_FINDINGS:
                match = raw_match or total_match
                self.errors.append({"file": name, "offset": offset + match.start(),
                                    "kind": "NATIVE_ERROR_OR_MPI_HARD_BLOCK"})
        try:
            line.decode("utf-8", "strict")
        except UnicodeDecodeError as exc:
            self.unknown_count += 1
            if len(self.unknown) < MAX_FINDINGS:
                self.unknown.append({"file": name, "offset": offset + exc.start, "line_offset": offset,
                                     "line_bytes": len(line), "raw_hex": line[exc.start:exc.end].hex(),
                                     "line_sha256": hashlib.sha256(line).hexdigest().upper()})
        self.warning_count += len(WARNING_TOKEN.findall(line))
        count = WARNING_TOTAL.search(line)
        if count:
            self.warning_totals += int(count[1])
        if name == "batch2a.out" and complete:
            self.completed += len(COMPLETED.findall(line))
            self.eof = self.eof or bool(EOF.search(line))

    def consume(self, name, state, raw):
        start = state.offset - len(state.pending)
        combined = state.pending + raw
        self.pending_bytes -= len(state.pending)
        # Split only complete native records. Keep the raw suffix for the next read.
        at = 0
        for end in re.finditer(b"\n", combined):
            last = end.end()
            if last - at > MAX_LINE_BYTES:
                raise RuntimeError(f"Native diagnostic line exceeded its bound: {name}")
            self.line(name, start + at, combined[at:last], complete=True)
            at = last
        state.pending = combined[at:]
        # Preserve the shared live scanner's byte-level severity check, including
        # a wrapped diagnostic header or a fatal record without a final newline.
        joined = state.raw_tail + raw
        match = RAW_BLOCKERS.search(joined) if not self.hard_count else None
        if match:
            self.hard_count += 1
            self.errors.append({"file": name, "offset": state.offset - len(state.raw_tail) + match.start(),
                                "kind": "NATIVE_ERROR_OR_MPI_HARD_BLOCK"})
        state.raw_tail = joined[-256:]
        state.offset += len(raw)
        state.digest.update(raw)
        self.pending_bytes += len(state.pending)
        self.peak_pending = max(self.peak_pending, self.pending_bytes)
        if len(state.pending) > MAX_LINE_BYTES or self.pending_bytes > MAX_PENDING_BYTES:
            raise RuntimeError("Pending native diagnostic line budget exceeded")

    def read_chunk(self, monitor, name, allowance):
        from windows_path_guard import key, logical

        path = self.work / name
        lease = monitor.boundary
        api = lease.api
        handle = api.k.CreateFileW(str(path), 0x80000080, 7, None, 3, 0x02200000, None)
        if handle == W.HANDLE(-1).value:
            raise C.WinError(C.get_last_error())
        try:
            proof = api.proof(handle)
            if (proof.attributes & 0x410 or proof.links != 1 or proof.volume != lease.root.volume
                    or key(proof.final) != key(logical(path)) or proof.size > self.cap):
                raise RuntimeError(f"Invalid raw diagnostic identity or byte count: {name}")
            state = self.captures.setdefault(name, Capture(proof.identity))
            if proof.identity != state.identity or proof.size < max(state.size, self.observed_sizes[name]):
                raise RuntimeError(f"Raw diagnostic was replaced or truncated: {name}")
            state.size = proof.size
            amount = min(CHUNK_BYTES, allowance, proof.size - state.offset)
            if amount:
                move = api.k.SetFilePointerEx
                move.argtypes = (W.HANDLE, C.c_longlong, C.POINTER(C.c_longlong), W.DWORD)
                move.restype = W.BOOL
                if not move(handle, state.offset, None, 0):
                    raise C.WinError(C.get_last_error())
                raw, _ = read_handle(api, handle, amount, retain_bytes=True)
                self.consume(name, state, raw)
            if lease.check(path).identity != state.identity:
                raise RuntimeError(f"Raw diagnostic identity changed during a read: {name}")
            return amount
        finally:
            api.close(handle)

    def live(self, monitor, *, force=False):
        """Use bounded work per call. False means already-discovered bytes remain."""
        now = time.monotonic()
        if force or now >= self.next_discovery:
            self.discover()
            self.next_discovery = now + .25
        budget = SCAN_QUANTUM
        for name, size in self.observed_sizes.items():
            state = self.captures.get(name)
            if state is None:
                self.read_chunk(monitor, name, 0)
                state = self.captures[name]
            while state.offset < size and budget:
                monitor.check()
                budget -= self.read_chunk(monitor, name, budget)
                if self.hard_count:
                    raise RuntimeError(f"A hard native error was captured in {name}")
            if state.offset < size:
                return False
        return True

    def review(self, monitor):
        while not self.live(monitor, force=True):
            monitor.check()
        captures = []
        for name, state in self.captures.items():
            pin = monitor.publish(self.work / name, "UNCHANGED_RAW_NATIVE_LOG",
                                  state.digest.hexdigest().upper(), state.identity)
            if pin["bytes"] != state.offset:
                raise RuntimeError(f"Raw log grew during final classification: {name}")
            if state.pending:
                offset = state.offset - len(state.pending)
                self.line(name, offset, state.pending, complete=False)
                if len(self.incomplete) < MAX_FINDINGS:
                    self.incomplete.append({"file": name, "offset": offset, "bytes": len(state.pending)})
            captures.append({"file": name, **pin})
        if self.hard_count:
            status = "NATIVE_ERROR_HARD_BLOCK"
        elif self.unknown_count:
            status = "UNKNOWN_ENCODING_REVIEW_REQUIRED"
        elif self.incomplete:
            status = "INCOMPLETE_NATIVE_LOG_RECORD_REVIEW_REQUIRED"
        elif self.warning_count or self.warning_totals:
            status = "WARNING_REVIEW_REQUIRED"
        else:
            status = "CLEAN_CLASSIFIED_LOGS"
        return {**self.progress(), "status": status, "captures": captures, "RUN_COMPLETED": self.eof,
                "unknown_encoding": self.unknown, "undecodable_line_count": self.unknown_count,
                "unfinished_records": self.incomplete, "emitted_warnings": self.warning_count,
                "reported_warning_totals": self.warning_totals, "hard_errors": self.errors,
                "hard_error_line_count": self.hard_count}

    def archive(self, monitor, review):
        """Copy each closed, protected raw file byte for byte into the run evidence."""
        from contextlib import closing
        from windows_path_guard import RootLease

        captures = review["captures"]
        total = sum(row["bytes"] for row in captures)
        monitor.check()
        if (total > self.cap or monitor.latest["work_and_evidence_bytes"] + total > monitor.caps["working_bytes"]
                or shutil.disk_usage(self.work).free < monitor.min_disk + total):
            raise RuntimeError("The complete raw log archive cannot fit within the signed work and disk budget")
        folder = monitor.evidence / "raw_logs"
        monitor.evidence_lease.verify_parent(monitor.evidence_lease.handle, monitor.evidence_lease.root)
        folder.mkdir(exist_ok=False)
        archived = {}
        with closing(RootLease(folder)) as lease:
            for original in captures:
                monitor.check()
                name = original["file"]
                source, target = self.work / name, folder / name
                source_proof = monitor.boundary.check(source)
                if source_proof.identity != original["identity"] or source_proof.size != original["bytes"]:
                    raise RuntimeError(f"Protected raw archive source changed: {name}")
                digest = hashlib.sha256()
                count = 0
                with source.open("rb") as raw, target.open("xb") as destination:
                    while block := raw.read(CHUNK_BYTES):
                        count += len(block)
                        if count > original["bytes"]:
                            raise RuntimeError(f"Protected raw archive source grew: {name}")
                        digest.update(block)
                        destination.write(block)
                    destination.flush()
                    os.fsync(destination.fileno())
                pin = digest.hexdigest().upper()
                target_proof = lease.check(target)
                if (count != original["bytes"] or pin != original["sha256"] or sha(target) != pin
                        or target_proof.size != count or target_proof.identity != lease.check(target).identity):
                    raise RuntimeError(f"Protected raw archive bytes or identity differ: {name}")
                archived[str(target)] = pin
        monitor.check()
        return {"files": archived, "copied_raw_bytes": total,
                "origin": "BYTE_IDENTICAL_COPIES_OF_PROTECTED_NATIVE_RAW_LOGS"}

    def progress(self):
        return {"native_completed_count": self.completed, "raw_peak_observed_bytes": self.peak_raw,
                "raw_budget_bytes": self.cap, "pending_peak_bytes": self.peak_pending,
                "logs_observed": len(self.captures)}
