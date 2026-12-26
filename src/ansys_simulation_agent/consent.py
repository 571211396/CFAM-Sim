"""Interactive local consent. A copy of an example or an old chat record is never a grant."""
import datetime as dt
import secrets
import re
from .portable import WORK


def verify_message(record, expected):
    if (not isinstance(record,dict) or set(record)!={"format","accepted_utc","nonce","decision"}
        or record.get("format")!="CFAM_LOCAL_CONFIRMATION_V1"
        or record.get("decision")!=expected or expected.get("decision")!="APPROVE_SINGLE_START"
        or not re.fullmatch(r"[0-9a-f]{32}",str(record.get("nonce","")))
        or not isinstance(record.get("accepted_utc"),str)
        or dt.datetime.fromisoformat(record["accepted_utc"]).utcoffset()!=dt.timedelta(0)):
        raise ValueError("Missing or mismatched local consent. Review and confirm this exact candidate.")


def confirm(candidate, parent=None):
    from .apdl_workbench_v14 import registry
    from .apdl_workbench import project
    from .apdl_platform.paths import project_path
    import json
    root=project_path(candidate)
    module=registry.channel(root)
    if module is None or registry.registered_claim(root) is not None:
        raise ValueError("Unknown or already consumed candidate")
    meta=module.verify(root)
    decision=project.load_json(root/"SINGLE_RUN_REQUEST.json")["standalone_approval_json"]
    prompt=("\nCFAM-Sim | One local MAPDL start / 本机单次求解\n"
            +json.dumps(decision,ensure_ascii=False,indent=2)+"\n"
            +json.dumps({k:meta[k] for k in ("backend","expected_solves","resources")},indent=2)
            +"\nThis may use a commercial license. Continue? / 将占用求解许可，是否确认？")
    if parent is None:
        import sys
        if not sys.stdin.isatty():
            raise ValueError("Interactive confirmation requires a terminal.")
        answer=input(prompt+"\nType the last 8 characters of release_sha256: ").strip()
        if answer!=decision["release_sha256"][-8:]:
            raise ValueError("Cancelled. No launch.")
    else:
        from tkinter import messagebox
        if not messagebox.askyesno("CFAM-Sim",prompt,parent=parent,default="no"):
            return None
    record={"format":"CFAM_LOCAL_CONFIRMATION_V1","accepted_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
            "nonce":secrets.token_hex(16),"decision":decision}
    verify_message(record,decision)
    path=WORK/"workbench/v14/runtime/confirmations"/(record["nonce"]+".json")
    project.write_exclusive(path,record)
    return path
