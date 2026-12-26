"""Only ACK publication changes. No APDL, scientific test or native launch.

The final APDL pathname is absent until a complete, flushed and closed staging
file is renamed on the same verified Windows volume. Windows os.rename does
not replace an existing destination. Existing strict C publication is retained.
This is not a power-loss transaction or proof of a historical MAPDL read.
"""
from pathlib import Path
from contextlib import closing
import ctypes as C
from ctypes import wintypes as W
import hashlib,msvcrt,ntpath,os,time,uuid,tomllib
from dataclasses import dataclass
from windows_path_guard import RootLease,PathGuardError,logical,key

PAYLOAD=b'BALLOW=1\n'
PAYLOAD_SHA=hashlib.sha256(PAYLOAD).hexdigest().upper()


def _event(monitor,event,**facts):
    monitor.lifecycle_event(event,utc_ns=time.time_ns(),monotonic_ns=time.monotonic_ns(),**facts)


def _validate(proof,path,root,identity=None):
    if (proof.volume!=root.volume or proof.links!=1 or proof.attributes&0x410 or
        key(proof.final)!=key(logical(path)) or
        key(ntpath.dirname(proof.final))!=key(root.final) or
        (identity is not None and proof.identity!=identity)):
        raise PathGuardError('ACK_IDENTITY_OR_WORK_ROOT_CONFLICT',path,
            expected_identity=identity,actual=proof.__dict__)


def _digest(api,handle):
    k=api.k
    k.SetFilePointerEx.argtypes=[W.HANDLE,C.c_longlong,C.POINTER(C.c_longlong),W.DWORD]
    k.SetFilePointerEx.restype=W.BOOL
    k.ReadFile.argtypes=[W.HANDLE,W.LPVOID,W.DWORD,C.POINTER(W.DWORD),W.LPVOID]
    k.ReadFile.restype=W.BOOL
    if not k.SetFilePointerEx(handle,0,None,0):raise C.WinError(C.get_last_error())
    data=C.create_string_buffer(len(PAYLOAD)+1);count=W.DWORD()
    if not k.ReadFile(handle,data,len(data),C.byref(count),None):raise C.WinError(C.get_last_error())
    if data.raw[:count.value]!=PAYLOAD:raise PathGuardError('ACK_PAYLOAD_MISMATCH')
    return hashlib.sha256(data.raw[:count.value]).hexdigest().upper()


@dataclass(frozen=True)
class VerifiedCaseAckLimit:
    max_steps:int
    case_path:str
    case_sha256:str


def load_case_ack_limit(case_path,expected_sha256):
    # Parse precisely the bytes whose SHA is pinned by the scientific release.
    # No default, no global step limit, no authorization inferred from a case.
    raw=Path(case_path).read_bytes()
    actual=hashlib.sha256(raw).hexdigest().upper()
    if not isinstance(expected_sha256,str) or actual!=expected_sha256:
        raise PathGuardError('ACK_CASE_CONFIGURATION_SHA_MISMATCH',case_path)
    try:
        maximum=tomllib.loads(raw.decode('utf-8'))['numerical']['max_steps']
    except (KeyError,UnicodeDecodeError,tomllib.TOMLDecodeError) as exc:
        raise PathGuardError('ACK_CASE_CONFIGURATION_INVALID',case_path) from exc
    if type(maximum) is not int or maximum<1:
        raise PathGuardError('ACK_CASE_STEP_LIMIT_INVALID',case_path)
    return VerifiedCaseAckLimit(maximum,str(Path(case_path).absolute()),actual)


def publish_ack(work,step,phase,monitor,*,case_limit):
    if type(case_limit) is not VerifiedCaseAckLimit or type(case_limit.max_steps) is not int or case_limit.max_steps<1:
        raise PathGuardError('ACK_VERIFIED_CASE_LIMIT_REQUIRED')
    if type(step) is not int or not 1<=step<=case_limit.max_steps or phase not in ('PRE','POST'):
        raise PathGuardError('ACK_STEP_OR_PHASE_INVALID')
    work=Path(work);final=work/f'g{phase.lower()}{step:03d}.ok'
    stage=work/f'ack_{uuid.uuid4().hex}.pending'
    monitor.check()
    with closing(RootLease(work)) as lease:
        api=lease.api;root=lease.root
        if root.identity!=monitor.boundary.root.identity or key(root.final)!=key(monitor.boundary.root.final):
            raise PathGuardError('ACK_MONITOR_WORK_ROOT_MISMATCH',work)
        facts={'step':step,'phase':phase,'stage':str(stage),'final':str(final),'root_identity':root.identity}
        # Exclusive create: never reuse another run's or a previous ACK's file.
        with stage.open('xb') as writer:
            identity=api.proof(msvcrt.get_osfhandle(writer.fileno())).identity
            _event(monitor,'ACK_STAGING_CREATED',**facts,identity=identity,final_visible=False)
            if writer.write(PAYLOAD)!=len(PAYLOAD):raise PathGuardError('ACK_SHORT_WRITE',stage)
            writer.flush();os.fsync(writer.fileno())
        _event(monitor,'ACK_WRITER_FLUSHED_AND_CLOSED',**facts,identity=identity,bytes=len(PAYLOAD))
        # Read-only retained handle: deny writes, allow rename. It has no DELETE
        # access that could prevent MAPDL opening the final name for reading.
        handle=api.k.CreateFileW(logical(stage),0x80000080,5,None,3,0x02200000,None)
        if handle==W.HANDLE(-1).value:raise C.WinError(C.get_last_error())
        try:
            before=api.proof(handle);_validate(before,stage,root,identity)
            if before.size!=len(PAYLOAD) or _digest(api,handle)!=PAYLOAD_SHA:
                raise PathGuardError('ACK_CLOSED_STAGING_INVALID',stage)
            lease.verify_parent(lease.handle,root);monitor.check()
            _event(monitor,'ACK_RENAME_BEGIN',**facts,identity=identity,sha256=PAYLOAD_SHA)
            # Same parent/volume. On Windows this is no-replace MoveFileExW;
            # no copy fallback, retry, destination unlink or os.replace.
            os.rename(logical(stage),logical(final))
            after=api.proof(handle);_validate(after,final,root,identity)
            if after.size!=len(PAYLOAD) or _digest(api,handle)!=PAYLOAD_SHA:
                raise PathGuardError('ACK_CHANGED_DURING_RENAME',final)
            _event(monitor,'ACK_RENAME_COMPLETE',**facts,identity=identity,sha256=PAYLOAD_SHA)
        finally:
            api.close(handle)
        # Existing same-handle SHA/identity verification + deny-write/delete
        # publication, not a B-name exemption. The reader may see a complete ACK
        # before this C commit; science was already accepted at the call seam.
        record=monitor.publish(final,f'PUBLISHED_{phase}_ACK',PAYLOAD_SHA,identity)
        _event(monitor,'ACK_STRICT_PUBLICATION_COMPLETE',**facts,identity=identity,sha256=PAYLOAD_SHA)
        return record
