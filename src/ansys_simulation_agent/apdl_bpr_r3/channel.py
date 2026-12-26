"""Bounded, exclusive file messages in the monitored ASCII Windows workspace."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re

from ansys_simulation_agent.apdl_bpr_r2.reader import protected_input
from ansys_simulation_agent.apdl_platform_smp.evidence import read_handle


MAX_MESSAGE_BYTES = 8192
MAX_RTH_BYTES = 512 * 1024**2


def prefix(token):
    if not re.fullmatch(r"[0-9a-f]{32}", token):
        raise ValueError("Invalid isolated DPF session token")
    return f"resident_{token}"


def packet(work, tag, sequence, suffix):
    return work / f"{tag}_{sequence:02d}.{suffix}"


def atomic_bytes(path, content):
    staged = path.with_suffix(path.suffix+".pending")
    with staged.open("xb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    # On Windows rename is non-replacing. All messages have one writer and one sequence.
    os.rename(staged, path)


def atomic_json(path, value):
    data = json.dumps(value, allow_nan=False, separators=(",", ":")).encode("ascii")+b"\n"
    if len(data) > MAX_MESSAGE_BYTES:
        raise ValueError("DPF message exceeds the fixed bound")
    atomic_bytes(path, data)


def read_packet(lease, path, cap=MAX_MESSAGE_BYTES):
    with protected_input(lease, path, cap) as (handle, p):
        raw, digest = read_handle(lease.api, handle, p.size, retain_bytes=True)
    return raw, {"sha256":digest, "identity": p.identity, "bytes":p.size}


def unpack_message(raw, token, sequence):
    def unique(pairs):
        item = dict(pairs)
        if len(item) != len(pairs):
            raise ValueError("Duplicate field in DPF message")
        return item

    msg = json.loads(raw.decode("ascii", errors="strict"), object_pairs_hook=unique)
    if (type(msg) is not dict or msg.get("token") != token or type(msg.get("sequence")) is not int
            or msg["sequence"] != sequence):
        raise ValueError("Unbound DPF message or stale sequence")
    return msg


@contextmanager
def held_checkpoint(lease, binding, suffix):
    if (not isinstance(binding, dict) or set(binding) != {"name", "identity", "bytes", "sha256"}
            or not isinstance(binding["name"], str)
            or not re.fullmatch(r"[a-zA-Z0-9_]+\."+suffix, binding["name"])
            or not isinstance(binding["sha256"], str)
            or not re.fullmatch(r"[A-F0-9]{64}", binding["sha256"])
            or type(binding["bytes"]) is not int):
        raise ValueError("Invalid checkpoint binding")
    path = Path(lease.input)/binding["name"]
    with protected_input(lease, path, MAX_RTH_BYTES) as (handle, info):
        _, digest = read_handle(lease.api, handle, info.size, retain_bytes=False)
        if (tuple(binding["identity"]) != info.identity or binding["bytes"] != info.size
                or binding["sha256"] != digest):
            raise RuntimeError(f"Checkpoint publication changed before DPF read: {path.name}")
        yield path
