from ansys_simulation_agent.portable import DRIVE
"""Windows handle-verified workspace accounting. No solver or scientific model code.

Canonical names come from live OS handles, never from prefix stripping.
Directory handles deny delete/rename; every ancestor and entry rejects reparse
points. A disappearing object needs kernel file-ID evidence AND an explicit
temporary role during an owned RPC lifecycle, not a substring in its filename.
"""
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from pathlib import PureWindowsPath
import ctypes as C
from ctypes import wintypes as W
import json
import ntpath
import os
import re
import threading
import time


class PathGuardError(RuntimeError):
    def __init__(self, code, path=None, **evidence):
        self.record = {'code': code, 'path': None if path is None else str(path), **evidence}
        super().__init__(json.dumps(self.record, ensure_ascii=False, sort_keys=True))


def logical(path):
    """Input syntax only; never constitutes target/containment verification."""
    text = os.fspath(path)
    if not isinstance(text, str) or '\x00' in text:
        raise PathGuardError('INVALID_PATH_TEXT', repr(text))
    text = text.replace('/', '\\')
    match = re.fullmatch(r'(?:\\\\\?\\)?([A-Za-z]):\\(.*)', text)
    if not match or match[1].upper() != DRIVE[0]:
        raise PathGuardError('NON_WORKSPACE_ABSOLUTE_DOS_PATH_BLOCKED', text)
    parts = tuple(v for v in match[2].split('\\') if v)
    if any(v in ('.', '..') or ':' in v for v in parts):
        raise PathGuardError('AMBIGUOUS_DOT_OR_STREAM_PATH', text)
    return '\\\\?\\' + DRIVE + '\\' + '\\'.join(parts)


def key(final):
    if not re.fullmatch(r'\\\\\?\\'+re.escape(DRIVE)+r'\\.*', final, re.IGNORECASE):
        raise PathGuardError('UNVERIFIED_FINAL_DOS_NAMESPACE', final)
    return ntpath.normcase(final.rstrip('\\'))


def contained(final, root):
    target, base = key(final), key(root)
    return target == base or target.startswith(base + '\\')


class FileInfo(C.Structure):
    _fields_ = [('attributes', W.DWORD), ('creation', W.FILETIME), ('access', W.FILETIME),
                ('write', W.FILETIME), ('volume', W.DWORD), ('size_high', W.DWORD),
                ('size_low', W.DWORD), ('links', W.DWORD), ('index_high', W.DWORD), ('index_low', W.DWORD)]


class DirectoryInfo(C.Structure):
    _fields_ = [('next', W.DWORD), ('index', W.DWORD), ('creation', C.c_longlong),
                ('access', C.c_longlong), ('write', C.c_longlong), ('change', C.c_longlong),
                ('size', C.c_longlong), ('allocation', C.c_longlong), ('attributes', W.DWORD),
                ('name_bytes', W.DWORD), ('ea', W.DWORD), ('short_length', C.c_byte),
                ('short_name', W.WCHAR * 12), ('file_id', C.c_ulonglong), ('name', W.WCHAR * 1)]


@dataclass(frozen=True)
class Proof:
    final: str
    volume: int
    file_id: int
    creation: int
    attributes: int
    size: int
    links: int

    @property
    def identity(self):
        return (self.volume, self.file_id, self.creation)


class WinAPI:
    """Read-only kernel handles. No directory/file creation or deletion API."""
    def __init__(self):
        if os.name != 'nt':
            raise PathGuardError('REAL_WINDOWS_API_REQUIRED')
        self.k = C.WinDLL('kernel32', use_last_error=True)
        self.k.CreateFileW.argtypes = [W.LPCWSTR, W.DWORD, W.DWORD, W.LPVOID, W.DWORD, W.DWORD, W.HANDLE]
        self.k.CreateFileW.restype = W.HANDLE
        self.k.CloseHandle.argtypes = [W.HANDLE]
        self.k.CloseHandle.restype = W.BOOL
        self.k.GetFileInformationByHandle.argtypes = [W.HANDLE, C.POINTER(FileInfo)]
        self.k.GetFileInformationByHandle.restype = W.BOOL
        self.k.GetFinalPathNameByHandleW.argtypes = [W.HANDLE, W.LPWSTR, W.DWORD, W.DWORD]
        self.k.GetFinalPathNameByHandleW.restype = W.DWORD
        self.k.GetFileInformationByHandleEx.argtypes = [W.HANDLE, C.c_int, W.LPVOID, W.DWORD]
        self.k.GetFileInformationByHandleEx.restype = W.BOOL
        self.k.GetFileType.argtypes = [W.HANDLE]
        self.k.GetFileType.restype = W.DWORD
        if DirectoryInfo.name.offset != 104:
            raise PathGuardError('WINDOWS_DIRECTORY_STRUCT_LAYOUT_UNSUPPORTED', offset=DirectoryInfo.name.offset)

    def open(self, path, directory=False):
        # FILE_READ_ATTRIBUTES; additionally FILE_LIST_DIRECTORY for directories.
        # FILE_FLAG_OPEN_REPARSE_POINT prevents following the final component.
        handle = self.k.CreateFileW(str(path), 0x80 | int(directory), 3 if directory else 7,
                                    None, 3, 0x02200000, None)
        if handle == W.HANDLE(-1).value:
            raise C.WinError(C.get_last_error())
        return handle

    def close(self, handle):
        if not self.k.CloseHandle(handle):
            raise C.WinError(C.get_last_error())

    def proof(self, handle):
        info = FileInfo()
        if not self.k.GetFileInformationByHandle(handle, C.byref(info)):
            raise C.WinError(C.get_last_error())
        if self.k.GetFileType(handle) != 1:
            raise PathGuardError('NON_DISK_HANDLE_BLOCKED')
        if info.attributes & 0x400:
            raise PathGuardError('REPARSE_POINT_BLOCKED', attributes=info.attributes)
        size = 512
        while size <= 32768:
            buffer = C.create_unicode_buffer(size)
            length = self.k.GetFinalPathNameByHandleW(handle, buffer, size, 0)
            if length == 0:
                raise C.WinError(C.get_last_error())
            if length < size:
                final = buffer.value
                key(final)
                return Proof(final, int(info.volume), (int(info.index_high) << 32) | int(info.index_low),
                             (int(info.creation.dwHighDateTime) << 32) | int(info.creation.dwLowDateTime),
                             int(info.attributes), (int(info.size_high) << 32) | int(info.size_low), int(info.links))
            size = length + 1
        raise PathGuardError('FINAL_PATH_TOO_LARGE_OR_UNSTABLE')

    def entries(self, handle):
        buffer = C.create_string_buffer(65536)
        mode = 11  # FileIdBothDirectoryRestartInfo, followed by FileIdBothDirectoryInfo.
        while True:
            if not self.k.GetFileInformationByHandleEx(handle, mode, buffer, len(buffer)):
                error = C.get_last_error()
                if error == 18:  # ERROR_NO_MORE_FILES, the one expected end condition.
                    return
                raise C.WinError(error)
            mode = 10
            offset = 0
            while True:
                entry = DirectoryInfo.from_buffer(buffer, offset)
                if entry.name_bytes % 2 or offset + 104 + entry.name_bytes > len(buffer):
                    raise PathGuardError('UNTRUSTWORTHY_KERNEL_DIRECTORY_RECORD', offset=offset)
                name = C.wstring_at(C.addressof(buffer) + offset + 104, entry.name_bytes // 2)
                if name not in ('.', '..'):
                    if not name or '\\' in name or '/' in name or ':' in name or not entry.file_id or entry.size < 0:
                        raise PathGuardError('INVALID_KERNEL_DIRECTORY_ENTRY', name)
                    yield {'name': name, 'file_id': int(entry.file_id), 'creation': int(entry.creation),
                           'attributes': int(entry.attributes), 'size': int(entry.size)}
                if not entry.next:
                    break
                if entry.next < 104 or offset + entry.next >= len(buffer):
                    raise PathGuardError('INVALID_DIRECTORY_NEXT_OFFSET', offset=offset)
                offset += entry.next


def explain(exc, phase, path, **more):
    if isinstance(exc, PathGuardError):
        return PathGuardError(exc.record['code'], path, phase=phase, cause=exc.record, **more)
    return PathGuardError('WINDOWS_PATH_VERIFICATION_FAILED', path, phase=phase,
                          exception_type=type(exc).__name__, reason=str(exc),
                          winerror=getattr(exc, 'winerror', None), **more)


class RootLease:
    def __init__(self, path, api=None):
        self.api = api or WinAPI()
        self.input = str(path)
        full = logical(path)
        self.handles = []
        try:
            parts = PureWindowsPath(full).parts
            current = parts[0]
            for part in ('', *parts[1:]):
                if part:
                    current = ntpath.join(current, part)
                handle = self.api.open(current, directory=True)
                self.handles.append(handle)
                proof = self.api.proof(handle)
                if not proof.attributes & 0x10:
                    raise PathGuardError('CONTROLLED_ROOT_ANCESTOR_NOT_DIRECTORY', current)
            self.handle = self.handles[-1]
            self.root = proof
        except BaseException as exc:
            self.close()
            raise explain(exc, 'PIN_ROOT_AND_ALL_ANCESTORS', path) from exc

    def close(self):
        for handle in reversed(self.handles):
            self.api.close(handle)
        self.handles.clear()

    def verify_parent(self, handle, expected):
        proof = self.api.proof(handle)
        if proof.identity != expected.identity or key(proof.final) != key(expected.final) or not contained(proof.final, self.root.final):
            raise PathGuardError('PINNED_PARENT_IDENTITY_OR_TARGET_CHANGED', proof.final)
        return proof

    def check(self, path):
        """Public ordinary/extended same-target check, without Path.resolve()."""
        full = logical(path)
        if not contained(full, logical(self.input)):
            raise PathGuardError('LEXICAL_PATH_OUTSIDE_CONTROLLED_ROOT', path, root=self.root.final)
        relative = ntpath.relpath(full, logical(self.input))
        parts = [] if relative == '.' else relative.split('\\')
        parent = self.root.final
        opened = []
        try:
            for part in parts[:-1]:
                parent = ntpath.join(parent, part)
                handle = self.api.open(parent, directory=True)
                opened.append(handle)
                p = self.api.proof(handle)
                if not contained(p.final, self.root.final) or p.volume != self.root.volume:
                    raise PathGuardError('ACTUAL_PARENT_TARGET_OUTSIDE_ROOT', path, actual=p.final)
            handle = self.api.open(str(path), directory=not parts)
            opened.append(handle)
            proof = self.api.proof(handle)
            if not contained(proof.final, self.root.final) or proof.volume != self.root.volume:
                raise PathGuardError('ACTUAL_HANDLE_TARGET_OUTSIDE_ROOT', path, actual=proof.final)
            if proof.links > 1 and not proof.attributes & 0x10:
                raise PathGuardError('AMBIGUOUS_MULTILINK_FILE_BLOCKED', path)
            return proof
        except BaseException as exc:
            raise explain(exc, 'VERIFY_ACTUAL_TARGET', path, root=self.root.final) from exc
        finally:
            for handle in reversed(opened):
                self.api.close(handle)


class RpcLifecycle:
    """Evidence issuer only; no process creation/termination or ownership changes."""
    def __init__(self):
        self.lock = threading.RLock()
        self.current = None
        self.sequence = 0

    @contextmanager
    def phase(self, label, owned):
        with self.lock:
            if self.current is not None:
                raise PathGuardError('OVERLAPPING_RPC_TEMPORARY_LIFECYCLE')
            self.sequence += 1
            token = {'sequence': self.sequence, 'label': label, 'owned_processes': owned,
                     'start_monotonic_s': time.monotonic()}
            self.current = token
        try:
            yield token
        finally:
            with self.lock:
                self.current = None

    def snapshot(self):
        with self.lock:
            return None if self.current is None else dict(self.current)


class AccountingPaths:
    def __init__(self, roots, lifecycle, policy, event=lambda *a, **k: None, api=None):
        self.api = api or WinAPI()
        self.lifecycle = lifecycle
        self.policy = policy
        self.event = event
        self.leases = []
        self.registry = {}
        try:
            for root in roots:
                self.leases.append(RootLease(root, self.api))
        except BaseException:
            self.close()
            raise

    def close(self):
        for lease in reversed(self.leases):
            lease.close()
        self.leases.clear()

    def register(self, lease, parent, path, entry):
        token = self.lifecycle.snapshot()
        if lease is not self.leases[0] or not token or not token['owned_processes']:
            return None
        if token['label'] not in self.policy['rpc_labels'] or entry['attributes'] & (0x400 | 0x10):
            return None
        # Only immediate work-root objects and explicitly reviewed full names.
        if key(parent.final) != key(lease.root.final):
            return None
        role = next((r for r in self.policy['roles'] if re.fullmatch(r['exact_name_regex'], entry['name'])), None)
        if role is None:
            return None
        identity = (parent.volume, entry['file_id'], entry['creation'])
        proof = {'role': role['role'], 'path': path, 'parent_identity': parent.identity,
                 'kernel_file_identity': identity, 'enumerated_size': entry['size'],
                 'kernel_non_reparse_attributes': entry['attributes'], 'RPC_lifecycle': token,
                 'evidence': 'GetFileInformationByHandleEx_FILE_ID_BOTH_DIR_INFO_FROM_PINNED_PARENT'}
        self.registry[(key(path), identity)] = proof
        self.event('CONTROLLED_TEMPORARY_OBJECT_REGISTERED', proof=proof)
        return proof

    def missing(self, lease, parent_handle, parent, path, entry, cause):
        identity = (parent.volume, entry['file_id'], entry['creation'])
        registered = self.registry.get((key(path), identity))
        if not registered or entry['attributes'] & (0x400 | 0x10):
            raise PathGuardError('UNREGISTERED_OR_CRITICAL_OBJECT_DISAPPEARED', path,
                                  kernel_file_identity=identity, winerror=getattr(cause, 'winerror', None)) from cause
        lease.verify_parent(parent_handle, parent)
        try:
            handle = self.api.open(path)
        except OSError as exc:
            if getattr(exc, 'winerror', None) not in (2, 3):
                raise explain(exc, 'RECONFIRM_REGISTERED_DELETION', path) from exc
        else:
            self.api.close(handle)
            raise PathGuardError('OBJECT_REAPPEARED_DELETION_NOT_PROVEN', path)
        self.event('VERIFIED_CONTROLLED_TEMPORARY_DELETION', proof=registered,
                   conservatively_counted_bytes=entry['size'])
        # Do not turn disappearance into zero disk usage during this sample.
        return entry['size']

    def scan(self, cancel=lambda: None, before_lstat=lambda *a: None):
        seen = set()
        total = 0
        for lease in self.leases:
            def walk(handle, parent):
                subtotal = 0
                lease.verify_parent(handle, parent)
                for entry in self.api.entries(handle):
                    cancel()
                    path = ntpath.join(parent.final, entry['name'])
                    if entry['attributes'] & 0x400:
                        raise PathGuardError('ENUMERATED_REPARSE_POINT_BLOCKED', path, entry=entry)
                    self.register(lease, parent, path, entry)
                    before_lstat(path, entry)
                    try:
                        metadata = os.lstat(path)
                        if metadata.st_file_attributes & 0x400:
                            raise PathGuardError('LSTAT_REPARSE_POINT_BLOCKED', path)
                        child = self.api.open(path, directory=bool(entry['attributes'] & 0x10))
                    except FileNotFoundError as exc:
                        subtotal += self.missing(lease, handle, parent, path, entry, exc)
                        continue
                    except BaseException as exc:
                        raise explain(exc, 'LSTAT_OR_OPEN_ENUMERATED_OBJECT', path, root=lease.root.final) from exc
                    try:
                        p = self.api.proof(child)
                        identity = (parent.volume, entry['file_id'], entry['creation'])
                        if p.identity != identity or p.volume != lease.root.volume or not contained(p.final, lease.root.final):
                            raise PathGuardError('ENUMERATED_IDENTITY_OR_ACTUAL_TARGET_CHANGED', path,
                                                  expected=identity, actual=asdict(p), root=lease.root.final)
                        if p.attributes & 0x10:
                            subtotal += walk(child, p)
                        elif p.identity not in seen:
                            if p.links > 1:
                                raise PathGuardError('AMBIGUOUS_MULTILINK_FILE_BLOCKED', path)
                            subtotal += max(entry['size'], p.size)
                            seen.add(p.identity)
                    except BaseException as exc:
                        raise explain(exc, 'VERIFY_ENUMERATED_HANDLE', path, root=lease.root.final) from exc
                    finally:
                        self.api.close(child)
                return subtotal
            try:
                total += walk(lease.handle, lease.root)
            except PathGuardError:
                raise
            except OSError as exc:
                raise explain(exc, 'HANDLE_DIRECTORY_ENUMERATION', lease.root.final) from exc
            except ValueError as exc:
                raise explain(exc, 'PATH_VALUE_ERROR_WITH_CONTEXT', lease.root.final) from exc
        return total
