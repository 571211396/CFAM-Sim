import argparse

from contextlib import ExitStack, closing

from dataclasses import asdict

import json

import os

from pathlib import Path

import re

import shutil

import subprocess

import sys

import time

import traceback

import numpy as np

from ansys_simulation_agent import storage

from ansys_simulation_agent.apdl_platform.paths import RESULTS, project_path

from ansys_simulation_agent.apdl_bpr_r2.logs import StreamingLogs

from ansys_simulation_agent.apdl_bpr_r2.reader import GIB, protected_input

from ansys_simulation_agent.apdl_platform_smp.evidence import Monitor, read_closed, read_json, sha

from ansys_simulation_agent.apdl_platform_smp.runner import (
    CANDIDATES, Evidence, argv, claim, configure, launch_lock, preflight,
)

from ansys_simulation_agent.apdl_platform_smp.surface import SurfaceCase, need

from ansys_simulation_agent.apdl_platform_smp.surface_run import vector





def observe_license(baseline,evidence,label):
    command = [str(baseline.LMUTIL),"lmstat","-f","ansys","-c",baseline.ENDPOINT]
    started = time.monotonic_ns()
    process = subprocess.run(command,capture_output=True,timeout=25)
    text = (process.stdout+process.stderr).decode("utf-8",errors="replace")
    evidence.write_json(label,{"argv":command,"exit_code":process.returncode,"stdout_stderr":text,
        "stdout_hex":process.stdout.hex(),"stderr_hex":process.stderr.hex(),"started_monotonic_ns":started,
        "finished_monotonic_ns":time.monotonic_ns()})
    return baseline.parse_lmstat(text,process.returncode,command)

def native_environment(scratch, endpoint):
    profile = scratch/"profile"
    profile.mkdir(exist_ok=False)
    for key in ("APPDATA","LOCALAPPDATA","WIN_PD_OVERRIDE_LOCAL_APPDATA","WIN_PD_OVERRIDE_APPDATA",
                "XDG_CACHE_HOME","XDG_DATA_HOME","MPLCONFIGDIR"):
        os.environ[key] = str(profile)
    os.environ.update(TEMP=str(scratch),TMP=str(scratch),TMPDIR=str(scratch),ANSYSLMD_LICENSE_FILE=endpoint)
    return {k:v for k,v in os.environ.items() if not k.upper().startswith("I_MPI_")}

def ready_preflight(reader,monitor,reference):
    from windows_path_guard import RootLease

    started = reader.start()

    def restore(role, filename):
        ref = reference[role]
        source = project_path(ref["path"])
        target = monitor.work/filename
        with closing(RootLease(source.parent)) as lease, protected_input(lease,source,GIB//2):
            with source.open("rb") as raw,target.open("xb") as output:
                shutil.copyfileobj(raw,output,1024*1024)
            pin = monitor.publish(target,"DPF_PROTECTED_PREFLIGHT_RTH" if role=="rth"
                                  else "DPF_PROTECTED_PREFLIGHT_DB",ref["sha256"])
        return target,pin

    rth,rp = restore("rth","dpf_startup_check.rth")
    db,dp = restore("db","dpf_startup_check.db")
    raw = project_path(reference["apdl_temp"]["path"])
    with closing(RootLease(raw.parent)) as lease, protected_input(lease,raw,16*1024**2):
        need(sha(raw)==reference["apdl_temp"]["sha256"],"DPF preflight temperature reference changed")
        expected = vector(raw.read_bytes(),reference["nodes"])
    v,meta = reader.read(rth,rp,nodes=reference["nodes"],elements=reference["elements"],
                         native_time=reference["native_time_s"],database=db,db_pin=dp)
    need(np.array_equal(v.view("<u8"),expected.view("<u8")),
         "Preflight DPF read differs from the frozen native APDL temperatures")
    return {"startup":started,"protected_read":meta,"temperatures_bitwise_equal":True,
            "readback_nodes":len(v),"resources":monitor.snapshot()}
