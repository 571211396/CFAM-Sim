"""File evidence and a bounded, Job-backed Batch resource supervisor."""

from contextlib import closing
import ctypes as C
from ctypes import wintypes as W
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import threading
import time

import psutil


def read_json(path):
    return json.loads(Path(path).read_bytes())


def write_json(path, data):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest().upper()


def read_handle(api, handle, size, *, retain_bytes):
    k = api.k
    k.ReadFile.argtypes = (W.HANDLE,W.LPVOID,W.DWORD,C.POINTER(W.DWORD),W.LPVOID)
    k.ReadFile.restype = W.BOOL
    buffer = C.create_string_buffer(128*1024)
    digest = hashlib.sha256()
    chunks = []
    while size:
        read = W.DWORD()
        if not k.ReadFile(handle,buffer,min(size,len(buffer)),C.byref(read),None):
            raise C.WinError(C.get_last_error())
        if not read.value:
            raise RuntimeError("Unexpected EOF while hashing a verified file handle")
        raw = buffer.raw[:read.value]
        digest.update(raw)
        if retain_bytes:
            chunks.append(raw)
        size -= read.value
    return b"".join(chunks),digest.hexdigest().upper()


def read_closed(path, work, *, publication=None):
    from windows_path_guard import RootLease, key, logical

    path = Path(path)
    with closing(RootLease(work)) as lease:
        api = lease.api
        # Share mode 7 permits reading a partial terminal marker. It may only
        # be acted on when the required complete bytes have been captured.
        handle = api.k.CreateFileW(str(path),0x80000080,7,None,3,0x02200000,None)
        if handle == W.HANDLE(-1).value:
            raise C.WinError(C.get_last_error())
        try:
            p = api.proof(handle)
            if (p.links != 1 or p.attributes & 0x410 or p.volume != lease.root.volume
                    or key(p.final)!=key(logical(path)) or len(Path(path).relative_to(work).parts)!=1
                    or p.size > 512*1024**2):
                raise RuntimeError(f"Invalid controlled export target: {path}")
            raw,digest = read_handle(api,handle,p.size,retain_bytes=True)
            after = api.proof(handle)
            name = lease.check(path)
            if p.identity!=after.identity or p.identity!=name.identity:
                raise RuntimeError(f"Export identity changed during read: {path}")
            proof = {"identity":p.identity,"sha256":digest,"bytes":p.size}
            if publication is not None:
                text = publication.encode("ascii")
                variants = (text+b"\n",text+b"\r\n")
                if (p.size>after.size or p.size>name.size or max(after.size,name.size)>len(text)+2
                        or not any(v.startswith(raw) for v in variants)):
                    raise RuntimeError(f"Invalid batch publication: {path}")
                if raw not in variants or after.size!=p.size or name.size!=p.size:
                    return None,proof
            elif after.size!=p.size or name.size!=p.size:
                raise RuntimeError(f"Export changed during read: {path}")
            return raw,proof
        finally:
            api.close(handle)


def controlled_bytes(root):
    """Measure regular files in the isolated namespace. Disappearing B data
    retain the size seen in enumeration when available; its actor is unknown."""
    from windows_path_guard import RootLease, contained, logical

    total = 0
    directories = [Path(root)]
    while directories:
        parent = directories.pop()
        try:
            directory = RootLease(parent)
        except FileNotFoundError:
            if parent == root:
                raise
            continue
        with closing(directory), os.scandir(parent) as iterator:
            if not contained(directory.root.final,logical(root)):
                raise RuntimeError(f"Actual scanned directory escaped the native workspace: {parent}")
            directory.verify_parent(directory.handle,directory.root)
            for entry in iterator:
                try:
                    snapshot=entry.stat(follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if snapshot.st_file_attributes & 0x400:
                    raise RuntimeError(f"Reparse point in an isolated run: {entry.path}")
                if stat.S_ISDIR(snapshot.st_mode):
                    directories.append(Path(entry.path))
                elif stat.S_ISREG(snapshot.st_mode):
                    total += snapshot.st_size
                    try:
                        actual=os.lstat(entry.path)
                    except FileNotFoundError:
                        continue
                    if actual.st_nlink != 1 or actual.st_file_attributes & 0x400 or not stat.S_ISREG(actual.st_mode):
                        raise RuntimeError(f"Multi-link or nonregular work file: {entry.path}")
                    total += max(0,actual.st_size-snapshot.st_size)
                else:
                    raise RuntimeError(f"Unsupported work file: {entry.path}")
    return total


class Monitor:
    def __init__(self, job, work, scratch, evidence, caps, *, heartbeat=3., min_disk=2*1024**3,
                 min_ram=512*1024**2, rss_timeout=2.):
        from windows_path_guard import RootLease

        self.job, self.work, self.scratch,self.evidence,self.caps = job,work,scratch,evidence,caps
        self.boundary=RootLease(work)
        self.scratch_lease=RootLease(scratch)
        self.evidence_lease=RootLease(evidence)
        self.fresh_for=heartbeat
        self.min_disk,self.min_ram,self.rss_timeout=min_disk,min_ram,rss_timeout
        self.publications={}
        self._lock=threading.RLock()
        self.job_lock=threading.Lock()
        self.stop=threading.Event()
        self.ready=threading.Event()
        self.fault=None
        self.last=time.monotonic()
        self.in_rss=None
        self.launched=None
        self.latest=None
        self.peak_bytes=0
        self.event_stream=(evidence/"LIFECYCLE.jsonl").open("x",encoding="utf-8",newline="\n")
        self.resource_stream=(evidence/"RESOURCE_SAMPLES.jsonl").open("x",encoding="utf-8",newline="\n")
        self.workers=[threading.Thread(target=self._sample_loop,name="batch-resource-sample",daemon=True),
                      threading.Thread(target=self._watchdog,name="batch-resource-watchdog",daemon=True)]

    def start(self):
        for thread in self.workers:
            thread.start()
        if not self.ready.wait(self.fresh_for):
            self._fail(RuntimeError("No actual first resource sample before the deadline"))
        self.check()

    def lifecycle_event(self,event,**facts):
        with self._lock:
            self.event_stream.write(json.dumps({"event":event,"monotonic_ns":time.monotonic_ns(),**facts},
                                               ensure_ascii=False,allow_nan=False)+"\n")
            self.event_stream.flush()

    def publish(self,path,role,expected_sha256=None,expected_identity=None):
        from windows_path_guard import key,logical

        self.check()
        path=Path(path)
        lease=self.boundary
        if path.parent!=self.work:
            raise RuntimeError(f"Unexpected scientific publication location: {path}")
        api=lease.api
        # Pin the bytes after the producer closes them. No write or delete
        # sharing is granted for a committed scientific output or signed input.
        handle=api.k.CreateFileW(str(path),0x80000080,1,None,3,0x02200000,None)
        if handle==W.HANDLE(-1).value:
            raise C.WinError(C.get_last_error())
        try:
            p=api.proof(handle)
            if (p.attributes&0x410 or p.links!=1 or p.volume!=lease.root.volume
                    or key(p.final)!=key(logical(path)) or (expected_identity is not None and p.identity!=expected_identity)):
                raise RuntimeError(f"Publication identity is invalid: {path}")
            if p.size>self.caps["working_bytes"]:
                raise RuntimeError(f"Publication exceeds the run data limit: {path}")
            _,digest=read_handle(api,handle,p.size,retain_bytes=False)
            end=api.proof(handle)
            if end.identity!=p.identity or end.size!=p.size or lease.check(path).identity!=p.identity:
                raise RuntimeError(f"Publication was changed: {path}")
            if expected_sha256 is not None and digest!=expected_sha256:
                raise RuntimeError(f"Publication SHA-256 mismatch: {path}")
            self.check()
            with self._lock:
                if path in self.publications:
                    raise RuntimeError(f"Duplicate committed publication: {path}")
                self.publications[path]=(handle,p.identity,p.size,digest,role)
            handle=None
        finally:
            if handle:
                api.close(handle)
        return {"sha256":digest,"identity":p.identity,"bytes":p.size,"role":role}

    def snapshot(self):
        for lease in (self.boundary,self.scratch_lease,self.evidence_lease):
            lease.verify_parent(lease.handle,lease.root)
        with self.job_lock:
            self.in_rss=time.monotonic()
            try:
                job=self.job.sample()
            finally:
                self.in_rss=None
        if job["owned_rss_bytes"]>self.caps["owned_rss_bytes"]:
            raise RuntimeError("The aggregate Job RSS limit was exceeded")
        work=sum(controlled_bytes(root) for root in (self.work,self.scratch,self.evidence))
        disk=shutil.disk_usage(self.work).free
        ram=psutil.virtual_memory().available
        if work>self.caps["working_bytes"] or disk<self.min_disk or ram<self.min_ram:
            raise RuntimeError(f"Resource limit: working_bytes={work} volume_free_bytes={disk} RAM={ram}")
        self.peak_bytes=max(self.peak_bytes,work)
        return {**job,"work_and_evidence_bytes":work,"volume_free_bytes":disk,"available_RAM_bytes":ram,
                "sample_monotonic_s":time.monotonic()}

    def _sample_loop(self):
        next_write=0.
        try:
            while not self.stop.is_set():
                sample=self.snapshot()
                if self.fault:
                    break
                self.latest=sample
                self.last=sample["sample_monotonic_s"]
                self.ready.set()
                if self.last>=next_write:
                    self.resource_stream.write(json.dumps(sample,allow_nan=False)+"\n")
                    self.resource_stream.flush()
                    next_write=self.last+2.
                self.stop.wait(.12)
        except BaseException as exc:
            self._fail(exc)

    def _watchdog(self):
        while not self.stop.wait(.05):
            now=time.monotonic()
            if self.in_rss is not None and now-self.in_rss>self.rss_timeout:
                self._fail(RuntimeError("Job RSS query exceeded the approved operation deadline"))
            elif now-self.last>self.fresh_for:
                self._fail(RuntimeError("No fresh completed resource sample"))
            elif self.launched is not None and now-self.launched>self.caps["wall_seconds"]:
                self._fail(RuntimeError("The authorized native wall-clock limit expired"))

    def _fail(self,exc):
        with self._lock:
            if self.fault is not None:
                return
            self.fault=f"{type(exc).__name__}: {exc}"
            self.stop.set()
            self.ready.set()
        if self.launched is not None:
            self.job.terminate()

    def check(self):
        if (self.fault is not None or (self.ready.is_set() and time.monotonic()-self.last>self.fresh_for)
                or any(not t.is_alive() for t in self.workers)):
            raise RuntimeError(self.fault or "Native resource monitor is stale or unavailable")

    def stop_monitor(self):
        self.stop.set()
        for thread in self.workers:
            if thread.ident is not None:
                thread.join(timeout=3.)
        return not any(t.is_alive() for t in self.workers)

    def verified_publications(self):
        rows={}
        with self._lock:
            for path,(handle,identity,size,digest,role) in self.publications.items():
                p=self.boundary.api.proof(handle)
                if p.identity!=identity or p.size!=size or self.boundary.check(path).identity!=identity:
                    raise RuntimeError(f"Protected published file identity changed: {path}")
                if sha(path)!=digest:
                    raise RuntimeError(f"Protected published file bytes changed: {path}")
                rows[str(path)]=digest
        return rows

    def close(self):
        for handle, *_ in self.publications.values():
            self.boundary.api.close(handle)
        self.resource_stream.close()
        self.event_stream.close()
        for lease in (self.evidence_lease,self.scratch_lease,self.boundary):
            lease.close()
