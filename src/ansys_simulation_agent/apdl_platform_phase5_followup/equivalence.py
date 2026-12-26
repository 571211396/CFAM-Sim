"""Test new R2 files against the scientific reference contained in the real R1 RSTs."""

import json
from contextlib import closing
from pathlib import Path

import numpy as np

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_bpr_r2.reader import protected_input
from ansys_simulation_agent.apdl_bpr_r3.worker import result_header
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase5.history import checked_bytes
from ansys_simulation_agent.apdl_platform_phase5.native import (
    compare_apdl, decode_inputs, mesh_for_apdl, stage_for_apdl,
)
from ansys_simulation_agent.apdl_platform_smp.evidence import read_json
from .restore import NATIVE


PAIR_LIMITS = {"displacement_m": 1e-12, "stress_Pa": .01, "elastic_strain": 1e-12, "reaction_N": 1e-8}


def raw_fields(reader, dpf, server, path, mesh, constraints):
    _, (u, stress, strain, rf) = reader.open_result(dpf, server, path)
    nodes, elems = mesh.node_ids, mesh.element_ids
    reactions = {int(node): v for node, v in zip(rf.scoping.ids, rf.data, strict=True)}
    return {"displacement_m": reader.entity_data(u,nodes,1,3),
            "stress_Pa": reader.entity_data(stress,elems,8,6),
            "elastic_strain": reader.entity_data(strain,elems,8,6),
            "reaction_N": np.array([reactions[i//3+1][i%3] for i in constraints])}


def check(cli, candidate, evidence, evidence_pin):
    """Works only on a completed R2 attempt, preserving its official statuses."""
    from windows_path_guard import RootLease

    cli.smp.configure(candidate)
    rel = read_json(candidate/"OFFLINE_RELEASE.json")
    require(evidence.parent == cli.smp.RUNS and rel["version"] == "APDL_PHASE5_GAUSS8_STRUCTURE_PROBE_20261202_R2",
            "Expected the signed Phase 5 R2 run")
    manifest = evidence/"NATIVE_EVIDENCE_SHA256_INDEX.json"
    verified_sha(manifest,evidence_pin)
    pins = read_json(manifest)["files"]
    receipt_file = evidence/"BATCH_NATIVE_RECEIPT.json"
    r = json.loads(checked_bytes(receipt_file,pins))
    claim = r["claim"]
    binding = claim["binding"]
    claimfile = Path(claim["path"])
    require(claimfile.parent == cli.smp.CLAIMS and binding["scope"] == rel["scope"]
            and r["MAPDL_launches"] == r["MAPDL_launch_attempts"] == 1
            and r["data_integrity"] is True and r["SOLVE_calls"] == 3 and r["actual_POST_ACK"] == [1,2,3],
            "Actual R2 three-stage receipts and authority required")
    verified_sha(claimfile,claim["sha256"])
    require(read_json(claimfile) == binding, "R2 claim content and receipt disagree")
    verified_sha(candidate/"OFFLINE_RELEASE.json",binding["release_sha256"])
    verified_sha(candidate/"batch_entry.py",binding["entry_sha256"])
    for name in ("REFERENCE.npz","STRUCTURAL_PROBE_PLAN.json","EXIT_REPAIR_EQUIVALENCE.json"):
        verified_sha(candidate/name,rel["files"][str(candidate/name)])
    mesh, rows, refs = decode_inputs(candidate)
    archive = read_json(NATIVE/"PHASE5_NATIVE_ARCHIVE_INDEX.json")["files"]
    work = Path(r["work"])
    require(work.resolve(strict=True) == work and work.parent == storage.storage_paths().mapdl_run_root.resolve(strict=True),
            "R2 working directory differs from the official controlled location")
    job_name = "JOB_EXIT.json" if str(evidence/"JOB_EXIT.json") in pins else "JOB_EXIT_AFTER_STOP.json"
    exit_record = json.loads(checked_bytes(evidence/job_name,pins))
    records = []
    dpf, server, reader = cli.dpf_reader()
    past = NATIVE/"native_results"
    try:
        with closing(RootLease(work)) as current, closing(RootLease(past)) as previous:
            for i,row in enumerate(rows,1):
                tag = f"{i:03}"
                rst = work/f"hist{tag}.rst"
                rb = past/rst.name
                db = work/f"hist{tag}.db"
                export = checked_bytes(work/f"hs{tag}.txt", pins)
                published = json.loads(checked_bytes(work/f"structural_stage{tag}.json", pins))
                require(all(published[k] == value for k,value in row.items()), "Signed R2 physical event identity changed")
                stage = stage_for_apdl(np.asarray(row["active"]),{int(k):v for k,v in row["fixed"].items()})
                ordered = sorted(stage.fixed)
                exported, _ = compare_apdl(export,mesh,row,refs,i)
                with (protected_input(current, rst, 8*1024**2) as (_,rst_identity),
                      protected_input(current, db, 8*1024**2) as (_,db_identity),
                      protected_input(previous, rb, 8*1024**2)):
                    pin = verified_sha(rst,pins[str(rst)])
                    db_pin = verified_sha(db,pins[str(db)])
                    for name, proof, digest in (("rst",rst_identity,pin),("db",db_identity,db_pin)):
                        release = published["native"][name]
                        require(release["identity"] == list(proof.identity) and release["sha256"] == digest,
                                "R2 DB or RST changed after POST")
                    verified_sha(rb,archive["native_results/"+rb.name]["sha256"])
                    require(result_header(rb) == result_header(rst) and result_header(rst)["PrecKey"] == 0,
                            "Native RST precision or geometry identity differs")
                    dpf_match = reader.read_history_result(dpf,server,rst,mesh_for_apdl(mesh),stage,exported)
                    a = raw_fields(reader,dpf,server,rb,mesh,ordered)
                    b = raw_fields(reader,dpf,server,rst,mesh,ordered)
                diffs={k:float(np.max(np.abs(v-b[k]))) for k,v in a.items()}
                require(all(v <= PAIR_LIMITS[k] for k,v in diffs.items()), "R1/R2 scientific tolerance exceeded")
                records.append({"R2_stage":i,"role":row["role"],"clock_s":row["physical_time_s"],"R2_RST_sha256":pin,
                                "R2_DB_committed_sha256":db_pin,"R2_APDL_DPF_agreement":dpf_match,
                                "R1_R2_DPF_max_abs":diffs})
    finally:
        server.shutdown()
    solver_core=[v for v in exit_record["members"] if Path(v["image"] or "").name.casefold()
                 in {"ansys251.exe","ansys.exe"}]
    log_path=work/"batch2a.out"
    logfile=checked_bytes(log_path,pins)
    after = logfile.rfind(b"/INPUT FILE= gpost003.ok")
    require(after >= 0,"R2 final POST consumption record is absent")
    return {"stages":records,"tolerances":PAIR_LIMITS,"additional_MAPDL":0,
            "original_R2_receipt_SHA256":sha_file(receipt_file),"original_R2_status":r["status"],
            "official_R2_safety_drain":r.get("safe_drain"),"kernel_job_active_count":exit_record["kernel_active_count"],
            "core_zero_exit_proven":len(solver_core)>=2 and all(
                v["exit_code"]==0 and v["process_signal_confirmed"] for v in solver_core),
            "controlled_termination":exit_record["controlled_termination"],"official_license_query":r.get("licenses"),
            "terminal_overwrite_failure_detected":b"unable to open file hist003.db" in logfile[after:],
            "terminal_default_save_detected":b"SAVE ALL MODEL DATA" in logfile[after:]}
