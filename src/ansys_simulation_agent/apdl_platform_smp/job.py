"""Windows Job Object launch, resource snapshots, and retained exit observations."""

import ctypes as C
from ctypes import wintypes as W
from dataclasses import dataclass
import os
import subprocess
import time

if os.name == "nt":
    import msvcrt

SIZE = C.c_size_t
FP = C.POINTER(W.FILETIME)
JobBasicAccounting = 1
JobProcessIds = 3
JobExtendedLimits = 9
KILL_ON_CLOSE = 0x2000
JOB_MEMORY = 0x200
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
SYNCHRONIZE = 0x100000
WAIT_TIMEOUT = 258
PROCESS_LIMIT = 128


class BasicLimits(C.Structure):
    _fields_ = [
        ("per_process_time",C.c_int64),("per_job_time",C.c_int64),("flags",W.DWORD),
        ("min_ws",SIZE),("max_ws",SIZE),("active",W.DWORD),("affinity",SIZE),
        ("priority",W.DWORD),("scheduling",W.DWORD),
    ]


class IoCounters(C.Structure):
    _fields_ = [(name,C.c_uint64) for name in
                ("reads","writes","other","read_bytes","write_bytes","other_bytes")]


class ExtendedLimits(C.Structure):
    _fields_ = [("basic",BasicLimits),("io",IoCounters),("process_memory",SIZE),
                ("job_memory",SIZE),("peak_process_memory",SIZE),("peak_job_memory",SIZE)]


class Accounting(C.Structure):
    _fields_ = [(s,C.c_int64) for s in ("user","kernel","period_user","period_kernel")] + [
        (s,W.DWORD) for s in ("faults","total","active","terminated")]


class Pids(C.Structure):
    _fields_ = [("assigned",W.DWORD),("listed",W.DWORD),("ids",SIZE*PROCESS_LIMIT)]


class Memory(C.Structure):
    _fields_ = [("size",W.DWORD),("faults",W.DWORD)] + [
        (s,SIZE) for s in ("peak_rss","rss","peak_pool","pool","peak_np","np","page","peak_page")]


class Startup(C.Structure):
    _fields_ = [("cb",W.DWORD),("reserved",W.LPWSTR),("desktop",W.LPWSTR),("title",W.LPWSTR)] + [
        (s,W.DWORD) for s in ("x","y","xsize","ysize","columns","rows","fill","flags")] + [
        ("show",W.WORD),("reserved_size",W.WORD),("reserved_bytes",W.LPVOID),
        ("input",W.HANDLE),("output",W.HANDLE),("error",W.HANDLE)]


class StartupEx(C.Structure):
    _fields_ = [("startup",Startup),("attributes",W.LPVOID)]


class ProcessInformation(C.Structure):
    _fields_ = [("process",W.HANDLE),("thread",W.HANDLE),("pid",W.DWORD),("tid",W.DWORD)]


class ProcessEntry(C.Structure):
    _fields_ = [("size",W.DWORD),("uses",W.DWORD),("pid",W.DWORD),("heap",SIZE),
                ("module",W.DWORD),("threads",W.DWORD),("parent",W.DWORD),("priority",W.LONG),
                ("flags",W.DWORD),("name",W.WCHAR*260)]


def bind_api():
    if os.name != "nt":
        raise RuntimeError("The Batch Job Object backend requires Windows")
    k = C.WinDLL("kernel32", use_last_error=True)
    b, d, h, v, z = W.BOOL, W.DWORD, W.HANDLE, W.LPVOID, SIZE
    signatures = {
        "CreateJobObjectW": ((v,W.LPCWSTR),h),
        "SetInformationJobObject": ((h,C.c_int,v,d),b),
        "QueryInformationJobObject": ((h,C.c_int,v,d,C.POINTER(d)),b),
        "TerminateJobObject": ((h,d),b),
        "IsProcessInJob": ((h,h,C.POINTER(b)),b),
        "GetCurrentProcess": ((),h),
        "OpenProcess": ((d,b,d),h),
        "CloseHandle": ((h,),b),
        "GetProcessId": ((h,),d),
        "GetProcessTimes": ((h,FP,FP,FP,FP),b),
        "GetExitCodeProcess": ((h,C.POINTER(d)),b),
        "WaitForSingleObject": ((h,d),d),
        "K32GetProcessMemoryInfo": ((h,C.POINTER(Memory),d),b),
        "QueryFullProcessImageNameW": ((h,d,W.LPWSTR,C.POINTER(d)),b),
        "InitializeProcThreadAttributeList": ((v,d,d,C.POINTER(z)),b),
        "UpdateProcThreadAttribute": ((v,d,z,v,z,v,v),b),
        "DeleteProcThreadAttributeList": ((v,),None),
        "CreateProcessW": ((W.LPCWSTR,W.LPWSTR,v,v,b,d,v,W.LPCWSTR,
                             C.POINTER(StartupEx),C.POINTER(ProcessInformation)),b),
        "ResumeThread": ((h,),d),
        "CreateToolhelp32Snapshot": ((d,d),h),
        "Process32FirstW": ((h,C.POINTER(ProcessEntry)),b),
        "Process32NextW": ((h,C.POINTER(ProcessEntry)),b),
    }
    for name,(args,result) in signatures.items():
        fn = getattr(k,name)
        fn.argtypes,fn.restype = args,result
    return k


def checked(result):
    if not result:
        raise C.WinError(C.get_last_error())
    return result


def process_snapshot(k):
    """A bounded, image-name-free ownership cross-check can use these PPIDs."""
    snapshot = k.CreateToolhelp32Snapshot(2,0)
    if snapshot == W.HANDLE(-1).value:
        raise C.WinError(C.get_last_error())
    try:
        row = ProcessEntry()
        row.size = C.sizeof(row)
        checked(k.Process32FirstW(snapshot,C.byref(row)))
        while True:
            yield int(row.pid),int(row.parent),row.name
            if not k.Process32NextW(snapshot,C.byref(row)):
                if C.get_last_error()!=18:
                    raise C.WinError(C.get_last_error())
                break
    finally:
        k.CloseHandle(snapshot)


@dataclass
class Member:
    handle: int
    pid: int
    created_filetime: int
    image: str | None
    image_query_winerror: int | None

    def record(self, code):
        return {"pid":self.pid, "creation_FILETIME":self.created_filetime,
                "image":self.image, "image_query_winerror":self.image_query_winerror, "exit_code":code}


class Job:
    def __init__(self, commit_bytes):
        self.k = bind_api()
        self.handle = checked(self.k.CreateJobObjectW(None,None))
        self.members = {}
        self.root = None
        self.terminated = False
        self.peak_sample_rss = 0
        self.parent_in_job = self.includes(self.k.GetCurrentProcess(), container=None)
        try:
            caps = ExtendedLimits()
            caps.basic.flags = KILL_ON_CLOSE | JOB_MEMORY
            caps.job_memory = commit_bytes
            checked(self.k.SetInformationJobObject(self.handle,JobExtendedLimits,C.byref(caps),C.sizeof(caps)))
            actual = self.query(JobExtendedLimits,ExtendedLimits)
            if actual.basic.flags != caps.basic.flags or actual.job_memory!=commit_bytes:
                raise RuntimeError("The kernel did not confirm the requested Job limits")
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, typ, value, tb):
        self.close()

    def close(self):
        if self.handle:
            # Owned descendant processes are removed by the kernel if the controller fails.
            try:
                if self.root and self.active_pids():
                    self.terminate()
                    end=time.monotonic()+2.
                    while self.active_pids() and time.monotonic()<end:
                        time.sleep(.025)
            finally:
                self.k.CloseHandle(self.handle)
                self.handle = None
        for member in self.members.values():
            self.k.CloseHandle(member.handle)
        self.members.clear()

    def includes(self, process, container=True):
        present = W.BOOL()
        checked(self.k.IsProcessInJob(process,self.handle if container else None,C.byref(present)))
        return bool(present.value)

    def query(self, cls, struct):
        data = struct()
        checked(self.k.QueryInformationJobObject(self.handle,cls,C.byref(data),C.sizeof(data),None))
        return data

    def active_pids(self):
        snapshot = self.query(JobProcessIds,Pids)
        if snapshot.assigned != snapshot.listed or snapshot.listed > PROCESS_LIMIT:
            raise RuntimeError("Incomplete kernel Job membership snapshot")
        return set(snapshot.ids[:snapshot.listed])

    def identity(self, handle):
        pid = checked(self.k.GetProcessId(handle))
        created,exited,kernel,user = (W.FILETIME() for _ in range(4))
        checked(self.k.GetProcessTimes(handle,C.byref(created),C.byref(exited),C.byref(kernel),C.byref(user)))
        return pid, (created.dwHighDateTime << 32) | created.dwLowDateTime

    def exit_status(self,handle):
        state = self.k.WaitForSingleObject(handle,0)
        if state == WAIT_TIMEOUT:
            return None
        if state != 0:
            raise C.WinError(C.get_last_error())
        code = W.DWORD()
        checked(self.k.GetExitCodeProcess(handle,C.byref(code)))
        return code.value

    def adopt(self, handle, expected_pid):
        pid, created = self.identity(handle)
        if expected_pid!=pid or not self.includes(handle):
            raise RuntimeError("Job member identity or kernel membership was not proved")
        size = W.DWORD(32768)
        path = C.create_unicode_buffer(size.value)
        image_ok = self.k.QueryFullProcessImageNameW(handle,0,path,C.byref(size))
        error = None if image_ok else C.get_last_error()
        row = Member(handle,pid,created,path.value if image_ok else None,error)
        self.members[pid] = row
        return row

    def launch(self, argv, cwd, env, console, before_create=None, before_resume=None):
        if self.root is not None:
            raise RuntimeError("A Job can consume only one native startup")
        if not os.path.isabs(argv[0]) or not os.path.isabs(str(cwd)):
            raise ValueError("Launch with an absolute executable and work directory")
        if any(not isinstance(k,str) or not isinstance(v,str) or "=" in k or "\0" in k+v
               for k,v in env.items()):
            raise ValueError("Malformed child environment")
        environment=C.create_unicode_buffer("\0".join(f"{k}={v}" for k,v in sorted(env.items(),key=lambda p:p[0].casefold()))+"\0\0")
        command=C.create_unicode_buffer(subprocess.list2cmdline(argv))
        length = SIZE()
        self.k.InitializeProcThreadAttributeList(None,2,0,C.byref(length))
        if not length.value or C.get_last_error()!=122:
            raise C.WinError(C.get_last_error())
        attrs = C.create_string_buffer(length.value)
        checked(self.k.InitializeProcThreadAttributeList(attrs,2,0,C.byref(length)))
        process = ProcessInformation()
        files = []
        handles = []
        try:
            files.append(open(os.devnull,"rb"))
            handles = [msvcrt.get_osfhandle(f.fileno()) for f in (files[0],console)]
            for h in handles:
                os.set_handle_inheritable(h,True)
            handle_list = (W.HANDLE*len(handles))(*handles)
            job_list = (W.HANDLE*1)(self.handle)
            for key,value in ((0x00020002,handle_list),(0x0002000D,job_list)):
                checked(self.k.UpdateProcThreadAttribute(attrs,0,key,value,C.sizeof(value),None,None))
            startup=StartupEx()
            startup.startup.cb=C.sizeof(startup)
            startup.startup.flags=0x100  # STARTF_USESTDHANDLES
            startup.startup.input=handles[0]
            startup.startup.output=startup.startup.error=handles[1]
            startup.attributes=C.cast(attrs,W.LPVOID)
            if before_create:
                before_create()
            # Attach atomically at CreateProcess, before any launcher instructions execute.
            flags=0x4 | 0x400 | 0x80000 | 0x08000000
            checked(self.k.CreateProcessW(argv[0],command,None,None,True,flags,environment,
                                          str(cwd),C.byref(startup),C.byref(process)))
            self.root=self.adopt(process.process,process.pid)
            active=self.active_pids()
            if self.root.pid not in active or self.exit_status(self.root.handle) is not None:
                raise RuntimeError("The suspended launcher is not a live member of its Job")
            if self.root.image is None or os.path.normcase(os.path.realpath(self.root.image))!=os.path.normcase(os.path.realpath(argv[0])):
                raise RuntimeError("The initial launcher image does not match the signed executable")
            if before_resume:
                before_resume()
            if self.k.ResumeThread(process.thread)!=1:
                raise RuntimeError("Unexpected launcher suspend count. Job was not allowed to proceed")
        except BaseException:
            if process.process:
                try:
                    self.terminate()
                finally:
                    if not self.root:
                        self.k.CloseHandle(process.process)
            raise
        finally:
            if process.thread:
                self.k.CloseHandle(process.thread)
            self.k.DeleteProcThreadAttributeList(attrs)
            for h in handles:
                os.set_handle_inheritable(h,False)
            for file in files:
                file.close()

    def sample(self):
        for _ in range(3):
            active=self.active_pids()
            rss=self._sample_members(active)
            after=self.active_pids()
            if after<=active:
                self.peak_sample_rss=max(self.peak_sample_rss,rss)
                return {"owned_rss_bytes":rss,"kernel_active_pids":sorted(after)}
        raise RuntimeError("Could not produce a current complete Job RSS sample")

    def _sample_members(self,active):
        sum_rss = 0
        # A listed member may exit before OpenProcess. It must disappear from a
        # fresh Job query, otherwise resource coverage is lost and the run stops.
        for pid in active:
            member = self.members.get(pid)
            if member is None:
                handle = self.k.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION|SYNCHRONIZE,False,pid)
                try:
                    checked(handle)
                    member = self.adopt(handle,pid)
                except OSError:
                    if handle:
                        self.k.CloseHandle(handle)
                    if pid in self.active_pids():
                        raise
                    continue
                except BaseException:
                    self.k.CloseHandle(handle)
                    raise
            if self.identity(member.handle)!=(member.pid,member.created_filetime):
                raise RuntimeError("Retained process handle identity changed")
            if self.exit_status(member.handle) is not None:
                if pid in self.active_pids():
                    raise RuntimeError("PID reuse or inconsistent kernel Job membership")
                continue
            memory=Memory()
            memory.size=C.sizeof(memory)
            if not self.k.K32GetProcessMemoryInfo(member.handle,C.byref(memory),memory.size):
                error=C.WinError(C.get_last_error())
                if self.exit_status(member.handle) is None or pid in self.active_pids():
                    raise error
            else:
                sum_rss+=memory.rss
        return sum_rss

    def escape_check(self):
        """Check observable children of held identities, without using image names.

        Services invoked through WMI/SCM can have a different parent. That
        relationship cannot be inferred from the Job or this snapshot.
        """
        for pid,parent,_ in process_snapshot(self.k):
            if parent not in self.members or pid in self.members:
                continue
            handle=self.k.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION|SYNCHRONIZE,False,pid)
            if not handle:
                if not any(row[0]==pid and row[1]==parent for row in process_snapshot(self.k)):
                    continue
                raise RuntimeError(f"Could not verify a live possible child of Job PID {parent}: {pid}")
            try:
                actual,ticks=self.identity(handle)
                if actual!=pid:
                    raise RuntimeError("Changed process identity during external-child verification")
                if ticks >= self.members[parent].created_filetime and not self.includes(handle):
                    raise RuntimeError(f"Observable process escaped the Job: {pid}, parent {parent}")
            finally:
                self.k.CloseHandle(handle)

    def terminate(self):
        if not self.terminated or self.active_pids():
            checked(self.k.TerminateJobObject(self.handle,0xE2000001))
            self.terminated=True

    def exits(self, deadline):
        while True:
            self.sample()
            accounting=self.query(JobBasicAccounting,Accounting)
            if accounting.active==0 and not self.active_pids():
                break
            if time.monotonic()>=deadline:
                raise RuntimeError("Job did not reach zero active processes")
            time.sleep(.025)
        self.escape_check()
        self.sample()
        statuses=[]
        for member in self.members.values():
            if self.identity(member.handle)!=(member.pid,member.created_filetime):
                raise RuntimeError("Retained process identity changed at exit")
            status=self.exit_status(member.handle)
            if status is None:
                raise RuntimeError("Job zero count conflicts with a live retained process")
            statuses.append(member.record(status))
        stats=self.query(JobExtendedLimits,ExtendedLimits)
        missed=accounting.total-len(statuses)
        if missed<0:
            raise RuntimeError("Kernel Job totals conflict with retained identities")
        return {
            "kernel_member_total":accounting.total,"kernel_active_count":accounting.active,
            "kernel_terminated_for_limit_count":accounting.terminated,
            "members":statuses,"unobserved_short_lived_members":missed,
            "all_retained_exit_codes_zero":bool(statuses) and all(row["exit_code"]==0 for row in statuses),
            "all_kernel_member_exit_codes_proven":missed==0,
            "controlled_termination":self.terminated,
            "kernel_job_commit_peak_bytes":stats.peak_job_memory,
            "peak_observed_job_rss_bytes":self.peak_sample_rss,
            "controller_in_preexisting_job":self.parent_in_job,
            "external_service_relationship": "NOT_PROVEN",
            "MPI_Finalize":"NOT_APPLICABLE_FOR_SMP",
        }
