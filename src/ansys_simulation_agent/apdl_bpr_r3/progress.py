"""Count native solve records independently of POST verification and commit."""

import hashlib
import json
import re

from ansys_simulation_agent.apdl_bpr_r2.logs import MAX_LINE_BYTES
from ansys_simulation_agent.apdl_bpr_r2.reader import protected_input
from ansys_simulation_agent.apdl_platform.native_messages import COMPLETED, EOF
from ansys_simulation_agent.apdl_platform_smp.evidence import read_closed
from ansys_simulation_agent.apdl_platform_smp.surface_run import vector


SOLVE_START = re.compile(rb"^[ \t]*\*{5}[ \t]+MAPDL[ \t]+SOLVE[ \t]+COMMAND[ \t]+\*{5}[ \t]*\r?\n?$")


def native_counts(out, byte_limit, *, lease=None, work_limit=None):
    """Count drained output, with bounded memory and a digest of the scanned bytes."""
    started = converged = total = 0
    complete = True
    eof = False
    hashed = hashlib.sha256()
    if not out.is_file():
        return {"native_solve_started":0, "native_solve_converged":0, "native_output_complete_scan":False,
                "native_run_completed_footer":False, "native_bytes_scanned":0, "native_progress_sha256":None}
    if lease is not None:
        with protected_input(lease,out,work_limit):
            return native_counts(out,byte_limit)
    with out.open("rb") as stream:
        while True:
            line = stream.readline(MAX_LINE_BYTES+1)
            if not line:
                break
            if len(line)>MAX_LINE_BYTES or total+len(line)>byte_limit:
                complete = False
                break
            total += len(line)
            hashed.update(line)
            if line.endswith(b"\n"):
                started += bool(SOLVE_START.fullmatch(line))
                converged += bool(COMPLETED.search(line))
                eof |= bool(EOF.search(line))
            elif line.strip():
                complete = False
        complete &= total == out.stat().st_size
    return {"native_solve_started":started,"native_solve_converged":converged,
            "native_output_complete_scan":complete, "native_run_completed_footer":eof,
            "native_bytes_scanned":total,"native_progress_sha256":hashed.hexdigest().upper()}


def post_ack_steps(lifecycle):
    steps = []
    if lifecycle.is_file():
        with lifecycle.open(encoding="utf-8",errors="strict") as stream:
            for raw in stream:
                try:
                    item = json.loads(raw)
                except ValueError:
                    return steps, "Invalid lifecycle record following the verified ACK prefix"
                if item.get("event") == "ACK_STRICT_PUBLICATION_COMPLETE" and item.get("phase") == "POST":
                    step = item["step"]
                    if type(step) is not int or step != len(steps)+1:
                        return steps, "POST ACK evidence is not strictly contiguous"
                    steps.append(step)
    return steps, None


def finish_progress(work,lifecycle,supervisor,log_cap,*,lease=None,work_limit=None):
    counts = native_counts(work/"batch2a.out",log_cap,lease=lease,work_limit=work_limit)
    acked, ack_error = post_ack_steps(lifecycle)
    exported = set(supervisor.exported_steps) if supervisor else set()
    verified = [row["step"] for row in supervisor.receipts if row["physical_enthalpy_pass"]] if supervisor else []
    extra_export_error = None
    # APDL cannot advance past a step without POST ACK. Inspect the single
    # outstanding export even if the failure occurred before the controller saw it.
    next_step = len(acked)+1
    if supervisor and next_step <= supervisor.case.steps and next_step not in exported:
        tag = supervisor.case.tag(next_step)
        marker, data = work/f"post{tag}.flag",work/f"t{tag}.txt"
        if marker.is_file() and data.is_file():
            try:
                raw,_ = read_closed(marker,work,publication=f"POST_READY_{tag}")
                temperature,_ = read_closed(data,work)
                if raw is not None:
                    vector(temperature,supervisor.case.mesh.node_count)
                    exported.add(next_step)
            except (OSError, ValueError, RuntimeError) as exc:
                extra_export_error = str(exc)
    return {**counts,"native_exported_steps":len(exported), "native_exported_step_numbers":sorted(exported),
            "controller_science_verified_steps":len(verified),"controller_science_verified_step_numbers":verified,
            "post_ack_committed_steps":len(acked),"post_ack_committed_step_numbers":acked,
            "outstanding_export_error":extra_export_error, "post_ack_evidence_error":ack_error}
