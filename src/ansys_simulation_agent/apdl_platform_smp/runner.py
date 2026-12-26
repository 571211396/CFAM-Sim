"""Authorized Batch-SMP execution. No tool here launches without a pinned grant."""

import argparse
from contextlib import ExitStack, contextmanager, closing
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
import traceback

import psutil

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_platform.paths import PROJECT, RESULTS, V12, V31, project_path
from ansys_simulation_agent.apdl_platform.native_messages import RAW_BLOCKERS, COMPLETED, EOF, WARNING_TOKEN
from .evidence import Monitor, read_closed, read_json, sha, write_json
from .job import Job, Accounting, JobBasicAccounting, bind_api, process_snapshot

CANDIDATES=RESULTS/"apdl_smp_candidates"
RUNS=RESULTS/"apdl_smp_runs"
OLD_IO = PATH_GUARD = PROJECT / "engine"
CLAIMS=RESULTS/"real_case2a_native_start_claims"
EXE=Path(str(__import__("ansys_simulation_agent.portable",fromlist=["MAPDL"]).MAPDL))
POLICY="BATCH_SMP_KERNEL_JOB_STRICT_PUBLICATION_RAW_DIAGNOSTICS_V1"
RELEASE_STATUS="OFFLINE_PREPARED_SMP_NATIVE_VALIDATION_PENDING"
UNSAFE=0x400
GIB=1024**3


def configure(candidate=None):
    sys.dont_write_bytecode=True
    storage.configure_process_storage()
    for path in (V31,V12,OLD_IO,PATH_GUARD,*([] if candidate is None else [candidate])):
        if str(path) not in sys.path:
            sys.path.insert(0,str(path))


def verified_candidate(root, *, check_files=True):
    root=project_path(root)
    v=read_json(root/"OFFLINE_RELEASE.json")
    if (root.parent!=CANDIDATES or v["status"]!=RELEASE_STATUS or v["engineering_policy"]!=POLICY
            or v["backend"]["name"]!="ANSYS_BATCH_SMP" or v["MAPDL_launches"]!=0 or v["SOLVE_calls"]!=0):
        raise ValueError("Candidate is not a sealed offline Batch-SMP package")
    if type(v["backend"]["threads"]) is not int or not 1<=v["backend"]["threads"]<=8:
        raise ValueError("Invalid approved shared-memory thread count")
    if check_files:
        for name,pin in v["files"].items():
            if sha(name)!=pin:
                raise RuntimeError(f"Frozen candidate dependency changed: {name}")
        expected={Path(name) for name in v["files"] if Path(name).parent==root/"thermal" and Path(name).suffix==".inp"}
        if expected!=set((root/"thermal").glob("*.inp")) or root/"thermal"/v["master"] not in expected:
            raise ValueError("The released APDL input set changed")
        actual=sum(p.read_bytes().splitlines().count(b"SOLVE") for p in expected)
        if actual!=v["expected_solves"]:
            raise ValueError("The exact SOLVE count differs from the approved release")
    return v


def argv(work, master, threads):
    return [str(EXE),"-b","nolist","-smp","-np",str(threads),"-j","batch2a",
            "-dir",str(work),"-i",str(work/master),"-o",str(work/"batch2a.out")]


class Evidence:
    def __init__(self, path):
        from windows_path_guard import RootLease

        target=project_path(path)
        if target.parent!=RUNS or not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]{1,100}",target.name):
            raise ValueError("Choose a fresh ASCII evidence ID directly under the SMP run index")
        target.parent.mkdir(parents=True,exist_ok=True)
        with closing(RootLease(target.parent)) as guard:
            guard.verify_parent(guard.handle,guard.root)
            target.mkdir(exist_ok=False)
        self.directory=target

    def write_json(self,name,value):
        if Path(name).name!=name:
            raise ValueError("Invalid evidence file name")
        write_json(self.directory/name,value)


def approved_grant(root, r, grant_file, digest):
    from structural_approval import validate_human_record

    if not grant_file or not digest:
        raise ValueError("Supply the separate formal user grant and its SHA-256")
    path=project_path(grant_file)
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest().upper()!=digest.upper():
        raise ValueError("The formal grant digest is invalid")
    grant=json.loads(raw)
    req={
        "scope":r["scope"],"version":r["version"],"engineering_policy_approval":POLICY,
        "maximum_starts":1,"SOLVE_authorized":True,
        "entry_sha256":sha(root/"batch_entry.py"),"release_sha256":sha(root/"OFFLINE_RELEASE.json"),
        "resources":r["resources"],"backend":r["backend"],"expected_solves":r["expected_solves"],
    }
    if any(grant.get(k)!=v or type(grant.get(k)) is not type(v) for k,v in req.items()):
        raise ValueError("Formal grant does not bind exact scope, policies, resources and code")
    if not isinstance(grant.get("authorization_id"),str) or not re.fullmatch(r"[a-zA-Z0-9_-]{16,96}",grant["authorization_id"]):
        raise ValueError("The grant needs a unique authorization ID")
    validate_human_record(grant,r["scope"],r["version"],req["entry_sha256"],req["release_sha256"])
    return grant


def claim(grant,evidence,work):
    from windows_path_guard import RootLease

    # One irreversible claim for the specific signed release, independent of
    # both evidence folder and any newly created copy of the same grant.
    raw=(grant["scope"]+":"+grant["release_sha256"]).encode("ascii")
    key=hashlib.sha256(raw).hexdigest().upper()
    binding={**grant,"state":"START_OCCUPIED_NON_RELEASABLE","work":str(work),
             "run_id":evidence.directory.name,"evidence_root":str(evidence.directory)}
    with closing(RootLease(CLAIMS)) as guard:
        guard.verify_parent(guard.handle,guard.root)
        path=CLAIMS/(key+".json")
        write_json(path,binding)
        proof=guard.check(path)
    return {"path":str(path),"sha256":sha(path),"identity":proof.identity,"binding":binding}


@contextmanager
def launch_lock():
    import msvcrt
    from windows_path_guard import RootLease

    shared=storage.PROJECT_ROOT/"results/apdl_smp_runs"
    with closing(RootLease(shared)):
        with (shared/"batch_smp.lock").open("a+b") as stream:
            stream.seek(0)
            msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)


def preflight(caps,evidence,label):
    active=[{"pid":pid,"image_name":name} for pid,_,name in process_snapshot(bind_api())
            if re.fullmatch(r"(?:ansys\d+|mapdl|mpiexec|hydra_(?:pmi|bstrap)_proxy)\.exe",name,re.I)]
    ram=psutil.virtual_memory().available
    disk=shutil.disk_usage(PROJECT).free
    evidence.write_json(label,{"other_active_native_jobs":active,"available_RAM_bytes":ram,"volume_free_bytes":disk})
    if active or ram<caps["startup_ram_bytes"] or disk<caps["startup_disk_bytes"]:
        raise RuntimeError("Native exclusivity, available RAM or workspace disk reserve was not met")
