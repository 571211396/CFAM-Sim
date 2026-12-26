"""Classify documented low-reference warnings after independent result checks."""

import hashlib
import math
import re


HEADING = re.compile(rb"^\s*\*\*\*\s+(WARNING|FATAL(?:\s+ERROR)?|ERROR)\s+\*\*\*", re.I)
WARNING_TOKEN = re.compile(rb"\*{3}\s*WARNING\s*\*{3}", re.I)
RAW_BLOCKERS = re.compile(rb"\*{3}\s*(?:ERROR|FATAL(?:\s+ERROR)?)\s*\*{3}|"
                          rb"attempting to use an mpi routine|mpi_abort|fatal error in (?:p?mpi)|"
                          rb"forrtl:\s*severe|segmentation fault|access violation", re.I)
REFERENCE = (r"A reference (force|heat flow) value times the tolerance is used by the Newton-Raphson method "
             r"for checking convergence\. The calculated reference (FORCE|HT FLOW) CONVERGENCE VALUE\s*=\s*"
             r"([+-]?[0-9.]+(?:[Ee][+-]?[0-9]+)?) is less than a threshold\. (.*?) Check results carefully\.")
COMPLETED = re.compile(rb"^\s*\*\*\*\s+LOAD STEP\s+\d+\s+SUBSTEP\s+\d+\s+COMPLETED\.", re.M)
EOF = re.compile(rb"^\s*\|\s+RUN COMPLETED\s+\|\s*$", re.M)
NEXT_SOLVER_RECORD = re.compile(rb"^\s*(?:(?:DISP|FORCE|HT FLOW|MOMENT) CONVERGENCE VALUE\s*=|EQUIL ITER\s+\d+\s+COMPLETED\.)")


def sha(raw):
    return hashlib.sha256(raw).hexdigest().upper()


def read_warnings(raw):
    """Record every emitted warning by exact byte offset and body hash."""
    raw.decode("utf-8", errors="strict")
    warnings, body, offset, start = [], [], 0, None
    for line in raw.splitlines(keepends=True):
        heading = HEADING.match(line)
        if start is not None:
            reference_tail = body and body[-1].rstrip().endswith(b"results carefully.")
            if heading or not line.strip() or line.lstrip().startswith((b">>>", b"***")) or (reference_tail and NEXT_SOLVER_RECORD.match(line)):
                warnings.append((start, b"".join(body)))
                start, body = None, []
            else:
                body.append(line)
                if sum(map(len, body)) > 2048:
                    raise ValueError("Unbounded warning body")
        if heading and heading[1].upper() == b"WARNING":
            start = offset
        offset += len(line)
    if start is not None:
        warnings.append((start, b"".join(body)))
    if len(warnings) != sum(1 for _ in WARNING_TOKEN.finditer(raw)):
        raise ValueError("Warning token is outside the verified native message format")
    result = []
    for offset, raw_message in warnings:
        normalized = " ".join(raw_message.decode("utf-8").split())
        match = re.fullmatch(REFERENCE, normalized)
        category, value = "UNCLASSIFIED_WARNING", None
        if normalized.startswith("Material property") and "below the supplied temperature range" in normalized:
            category = "MATERIAL_TABLE_RANGE_WARNING"
        elif match:
            method, field, value_text, threshold = match.groups()
            if method == "force" and field == "FORCE" and threshold == (
                "This threshold is internally calculated. You can overwrite it by specifying MINREF on the CNVTOL command."
            ):
                category = "LOW_REFERENCE_FORCE"
            if method == "heat flow" and field == "HT FLOW" and threshold == (
                "This threshold defaults to 1.0e-6 or is specified as MINREF on the CNVTOL command."
            ):
                category = "LOW_REFERENCE_HEAT_FLOW"
            value = float(value_text)
            if not math.isfinite(value) or value < 0:
                raise ValueError("Invalid native reference warning value")
        result.append({"offset": offset, "category": category, "value": value,
                       "body": normalized, "body_sha256": sha(raw_message)})
    return result


def classify_logs(solver, companion, proof):
    """Evaluate original bytes. The final accepted scientific state is supplied by the caller."""
    logs = (solver, *companion)
    result = {"raw_sha256": [sha(raw) for raw in logs], "allows_close": False,
              "basis": "Actual result sets, complete native convergence/EOF, independent balance, natural exits"}
    native_errors = [{"log_index": index, "byte_offset": match.start(), "token_hex": match[0].hex()}
                     for index, raw in enumerate(logs) for match in RAW_BLOCKERS.finditer(raw)]
    encoding_errors = []
    for index, raw in enumerate(logs):
        try:
            raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            encoding_errors.append({"log_index": index, "byte_offset": exc.start, "bytes_hex": raw[exc.start:exc.end].hex()})
    result.update(native_error_findings=native_errors, first_encoding_errors=encoding_errors)
    if native_errors:
        return {**result, "status": "NATIVE_ERROR_OR_MPI_HARD_BLOCK"}
    if encoding_errors:
        return {**result, "status": "UNKNOWN_ENCODING_HARD_BLOCK"}
    try:
        extracted = [read_warnings(raw) for raw in logs]
    except (OverflowError, ValueError):
        return {**result, "status": "INVALID_WARNING_EVIDENCE_HARD_BLOCK"}
    result["classified_warnings"] = extracted
    reported = re.findall(rb"NUMBER OF WARNING MESSAGES ENCOUNTERED=\s*(\d+)", solver)
    if not any(extracted) and (not reported or reported == [b"0"]):
        return {**result, "status": "NO_EMITTED_WARNING", "allows_close": True}

    expected = {"thermal": "LOW_REFERENCE_HEAT_FLOW", "structural": "LOW_REFERENCE_FORCE"}.get(proof.get("physics"))
    warning_bodies = {w["body"] for w in extracted[0]}
    if (expected is None or len(reported) != 1 or int(reported[0]) != len(extracted[0])
            or any(w["category"] != expected or w["body"] not in warning_bodies for log in extracted for w in log)
            or not EOF.search(solver) or len(COMPLETED.findall(solver)) != proof.get("expected_solves")
            or not all(proof.get(key) is True for key in ("all_native_fields_verified", "independent_balance_pass",
                                                          "strict_scientific_gates_pass", "natural_process_exits"))):
        return {**result, "status": "WARNING_WITHOUT_SUFFICIENT_SEMANTIC_AND_SCIENTIFIC_SUPPORT"}
    return {**result, "status": "SPECIFIC_REFERENCE_WARNING_REVIEWED", "allows_close": True}
