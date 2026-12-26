import csv

from datetime import datetime, timedelta, timezone

import json

from pathlib import Path

import re

from zipfile import ZipFile

from ansys_simulation_agent.apdl_platform_smp import runner as smp

from ansys_simulation_agent.apdl_platform_smp.evidence import read_json, sha, write_json

from ansys_simulation_agent.apdl_platform_smp.surface import need

from . import review


from .production_closeout import (
    CLIENTS, LICENSE_EXIT_SECONDS, POLICY, SOLVER, core_members, exited_zero, identity, image_key, job_drained,
)


def authenticated_license(root, prefix, expected, pins):
    import io_validation as baseline

    path = review.pinned_path(root / f"LICENSE_{prefix}_RAW.json", pins)
    record = read_json(path)
    command = [str(baseline.LMUTIL), "lmstat", "-f", "ansys", "-c", baseline.ENDPOINT]
    need(record["argv"] == command and record["exit_code"] == 0
         and record["started_monotonic_ns"] < record["finished_monotonic_ns"],
         "The official licensing query did not return a usable result")
    raw = (bytes.fromhex(record["stdout_hex"]) + bytes.fromhex(record["stderr_hex"])).decode("utf-8")
    parsed = baseline.parse_lmstat(raw, record["exit_code"], command)
    observed = {key: parsed[key] for key in ("issued", "in_use", "available")}
    need(observed == {key: expected[key] for key in observed}, "Official licensing bytes differ from the native summary")
    return path, record, observed
