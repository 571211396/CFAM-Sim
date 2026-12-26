"""Parse a standalone JSON approval for a local, single-use candidate."""
import hashlib
import json
import re

import paths_local
from paths_v12 import workspace_path


def approval_payload(scope, version, entry_sha, release_sha):
    return {"decision": "APPROVE_SINGLE_START", "scope": scope, "version": version,
            "entry_sha256": entry_sha, "release_sha256": release_sha}


def distinct_keys(pairs):
    unique = dict(pairs)
    if len(unique) != len(pairs):
        raise ValueError("Duplicate approval property")
    return unique


from ansys_simulation_agent.consent import verify_message


def validate_human_record(grant, scope, version, entry_sha, release_sha):
    try:
        path = workspace_path(grant["human_approval_record"])
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest().upper() != grant["human_approval_record_sha256"]:
            raise ValueError("User approval record SHA-256 mismatch")
        verify_message(json.loads(raw), approval_payload(scope, version, entry_sha, release_sha))
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise RuntimeError("PINNED_EXPLICIT_STRUCTURAL_APPROVAL_REQUIRED") from exc
