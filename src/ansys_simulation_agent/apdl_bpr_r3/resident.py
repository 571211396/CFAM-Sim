"""Controller side of the one-process, sequential DPF channel."""

import ctypes as C
from ctypes import wintypes as W
from pathlib import Path
import sys
import time
import uuid

from ansys_simulation_agent.apdl_bpr_r2.reader import (
    MAX_PAYLOAD_BYTES, ReaderLaunch, parse_payload, worker_environment,
)
from .channel import atomic_json, packet, prefix, read_packet, unpack_message
from .job_exit import TrackedJob


STARTUP_SECONDS = 120
READ_SECONDS = 20
SHUTDOWN_SECONDS = 45
PRODUCTION_REQUESTS = 6  # Preflight, four signed checkpoints, STOP.
WORKER = Path(__file__).with_name("worker.py").resolve()


class ResidentReader:
    def __init__(self, monitor, *, maximum_requests=PRODUCTION_REQUESTS, worker=WORKER):
        self.monitor = monitor
        self.work = monitor.work
        self.token = uuid.uuid4().hex
        self.tag = prefix(self.token)
        self.group = TrackedJob(monitor.caps["job_commit_bytes"])
        self.process = ReaderLaunch(monitor.job)
        self.worker = worker
        self.maximum_requests = maximum_requests
        self.sequence = 0
        self.preflight_passed = False
        self.child_pid = None
        self.started = self.closed = False
        self.reads = []
        self.exit_proof = None
        self.console = self.work/"dpf_resident.raw"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.group.close()

    def log(self, stage, **facts):
        self.monitor.lifecycle_event(stage, reader_sequence=self.sequence, **facts)

    def start(self):
        if self.started:
            raise RuntimeError("A resident reader may initialize only once")
        self.started = True
        t = time.monotonic()
        scratch = self.monitor.scratch/"resident_dpf"
        scratch.mkdir(exist_ok=False)
        (scratch/"profile").mkdir(exist_ok=False)
        env = worker_environment(self.work,scratch)
        env["MPLCONFIGDIR"] = str(scratch/"profile")
        self.log("DPF_WORKER_LAUNCH_BEGIN", executable=sys.executable, scratch=str(scratch),
                 temporary_directory=env["TEMP"], profile=env["APPDATA"], mplconfigdir=env["MPLCONFIGDIR"])

        def attach():
            member = self.process.root
            assign = self.group.k.AssignProcessToJobObject
            assign.argtypes, assign.restype = (W.HANDLE,W.HANDLE), W.BOOL
            if not assign(self.group.handle,member.handle):
                raise C.WinError(C.get_last_error())
            if not self.monitor.job.includes(member.handle) or not self.group.includes(member.handle):
                raise RuntimeError("Resident worker not bound to the two Jobs")
            self.group.sample()
            self.group.root = self.group.members[member.pid]
            self.monitor.check()

        args = [sys.executable,"-I","-B","-X","utf8",str(self.worker),str(self.work),self.token,str(self.maximum_requests)]
        with self.console.open("xb",buffering=0) as raw, self.monitor.job_lock:
            self.monitor.check()
            self.process.launch(args,self.work,env,raw,before_resume=attach)
        self.log("DPF_WORKER_CREATED", process=self.process.root.record(None))
        msg = self._wait("INITIALIZED",t+STARTUP_SECONDS)
        if msg.get("dpf_version") != "9.1" or msg.get("context") != "ENTRY":
            raise RuntimeError("Unexpected DPF reader implementation or license context")
        self.group.sample()
        self.child_pid = msg["pid"]
        if self.child_pid not in self.group.active_pids() or self.child_pid not in self.group.members:
            raise RuntimeError("DPF interpreter in response is outside the retained Worker Job")
        elapsed = time.monotonic()-t
        self.log("DPF_SERVER_INITIALIZED", child_pid=self.child_pid, elapsed_s=elapsed, context="ENTRY")
        return {"elapsed_s":elapsed,"reply":msg,"launcher":self.process.root.record(None),
                "interpreter":self.group.members[self.child_pid].record(None)}

    def require_alive(self):
        self.monitor.check()
        if not self.process.root or self.closed:
            raise RuntimeError("The resident DPF reader is not available")
        root = self.process.root
        if self.monitor.job.identity(root.handle) != (root.pid,root.created_filetime):
            raise RuntimeError("The resident DPF launcher identity changed")
        if (self.monitor.job.exit_status(root.handle) is not None or
                not self.monitor.job.includes(root.handle) or not self.group.includes(root.handle)):
            raise RuntimeError("Resident DPF launcher exited or escaped before completing its protocol")
        if self.child_pid is not None:
            member = self.group.members[self.child_pid]
            if (self.group.identity(member.handle) != (member.pid,member.created_filetime)
                    or self.group.exit_status(member.handle) is not None
                    or not self.group.includes(member.handle) or not self.monitor.job.includes(member.handle)):
                raise RuntimeError("Resident Python interpreter exited or lost its Job identity")

    def _wait(self, state, deadline):
        path = packet(self.work,self.tag,self.sequence,"reply")
        while time.monotonic() < deadline:
            self.monitor.check()
            if path.exists():
                raw, proof = read_packet(self.monitor.boundary,path)
                msg = unpack_message(raw,self.token,self.sequence)
                if (msg.get("state") != state or type(msg.get("pid")) is not int
                        or msg["pid"] <= 0 or (self.child_pid is not None and msg["pid"] != self.child_pid)):
                    raise ValueError("Resident DPF state or process ID disagrees with the request")
                self.monitor.publish(path,"DPF_RESIDENT_REPLY",proof["sha256"],proof["identity"])
                if time.monotonic() >= deadline:
                    break
                return msg
            code = self.monitor.job.exit_status(self.process.root.handle)
            if code is not None:
                # The worker can exit successfully immediately after publishing STOP.
                if state == "SERVER_RELEASED" and code == 0 and path.exists():
                    continue
                raise RuntimeError(f"DPF worker exited before {state}, code 0x{code:08X}")
            if state != "SERVER_RELEASED":
                self.require_alive()
            time.sleep(.025)
        raise TimeoutError(f"Resident DPF deadline exceeded awaiting {state}, request {self.sequence}")

    def _send(self, command, **extra):
        if self.sequence >= self.maximum_requests:
            raise RuntimeError("Resident DPF request quota exhausted")
        self.sequence += 1
        self.monitor.boundary.verify_parent(self.monitor.boundary.handle,self.monitor.boundary.root)
        path = packet(self.work,self.tag,self.sequence,"req")
        atomic_json(path,{"token":self.token,"sequence":self.sequence,"command":command,**extra})
        self.monitor.publish(path,"DPF_RESIDENT_REQUEST")
        self.log("DPF_REQUEST_COMMITTED",command=command)

    def read(self, rth, rth_pin, *, nodes, elements, native_time, deadline=None,
             database=None, db_pin=None, precision_key=0):
        self.require_alive()
        before = time.monotonic()
        limit = before + READ_SECONDS
        if deadline is not None:
            limit = min(limit,deadline)
        if before >= limit:
            raise TimeoutError("No POST time left for protected DPF read")

        def binding(path,pin):
            if path.parent != self.work:
                raise ValueError("Resident DPF source is outside its protected workspace")
            info = self.monitor.boundary.check(path)
            if info.identity != tuple(pin["identity"]) or info.size != pin["bytes"]:
                raise ValueError("DPF source identity changed")
            return {"name":path.name,"identity":list(info.identity),"bytes":info.size,"sha256":pin["sha256"]}

        result = binding(rth,rth_pin)
        db = None if database is None else binding(database,db_pin)
        self._send("READ",rth=result,db=db,precision_key=precision_key)
        reply = self._wait("READ",limit)
        if reply.get("rth") != result or reply.get("db") != db:
            raise ValueError("DPF result references the wrong protected checkpoint")
        path = packet(self.work,self.tag,self.sequence,"bin")
        raw, proof = read_packet(self.monitor.boundary,path,MAX_PAYLOAD_BYTES)
        values, meta = parse_payload(raw,nodes=nodes,elements=elements,native_time=native_time,
                                     precision_key=precision_key)
        if binding(rth,rth_pin) != result or (db is not None and binding(database,db_pin) != db):
            raise RuntimeError("Checkpoint identity changed during protected read")
        payload = self.monitor.publish(path,"DPF_RESIDENT_PAYLOAD",proof["sha256"],proof["identity"])
        self.require_alive()
        elapsed = time.monotonic()-before
        if time.monotonic() >= limit:
            raise TimeoutError("Resident DPF payload verification exceeded the read deadline")
        record = {**meta,"worker_pid":self.child_pid,"sequence":self.sequence,"elapsed_s":elapsed,
                  "RTH_SHA256":result["sha256"],"payload":payload}
        self.reads.append(record)
        self.log("DPF_READ_VERIFIED", input=rth.name, elapsed_s=elapsed)
        return values,record

    def shutdown(self):
        self.require_alive()
        before = time.monotonic()
        deadline = before+SHUTDOWN_SECONDS
        self._send("STOP")
        self._wait("SERVER_RELEASED",deadline)
        self.exit_proof = self.group.exits(deadline,check=self.monitor.check)
        if (not self.exit_proof["all_retained_exit_codes_zero"]
                or self.exit_proof["controlled_termination"] or self.exit_proof["kernel_terminated_for_limit_count"]):
            raise RuntimeError("Resident DPF shutdown and licensing helpers were not confirmed")
        self.closed = True
        elapsed = time.monotonic()-before
        self.log("DPF_WORKER_CLOSED", elapsed_s=elapsed, status=self.exit_proof["nature"])
        return {"elapsed_s":elapsed,"exit":self.exit_proof}
