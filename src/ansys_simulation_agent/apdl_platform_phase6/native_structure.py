"""Build the signed structural history from completed Phase 6 native data."""

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np

from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase3.replay import Projection, atomic_npz
from ansys_simulation_agent.apdl_platform_phase5 import runner as baseline
from ansys_simulation_agent.apdl_platform_phase5.native import TOLERANCE, audit_commands, compare_apdl, decode_inputs, driver
from ansys_simulation_agent.apdl_platform_phase5_followup import coordinate_release, native_suite, refined_laminate, structural_dpf
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.evidence import read_json, write_json

from . import native_release_r2, structural_transfer
from .native_history import CommittedProcess
from .solid_reference import recover_gauss
from .subcells import split_hex8


NAME = "apdl_phase6_multitrack_structural_history_20261203_r1"
VERSION = NAME.upper()
SCOPE = "APDL_PHASE6_MULTITRACK_STRUCTURAL_HISTORY_20261203_SINGLE_RUN"
ENGINE = "signed_process_structure_engine.py"
STATUS = "OFFLINE_PREPARED_PHASE6_NATIVE_STRUCTURAL_HISTORY_PENDING"
SOURCE = "PHASE6_VERIFIED_NATIVE_JOINT_HISTORY_AND_SPATIAL_REVIEW_V1"
TEMPLATE_RELEASE_SHA256 = "RETIRED_NOT_A_PUBLIC_INPUT"
SPATIAL_LIMITS = {"displacement_relative":.02, "curvature_relative":.02, "Sxx_relative":.05,
                  "elastic_xx_relative":.05, "force_abs_N":1e-7, "moment_abs_Nm":1e-10}
MIB, GIB = 1024**2, 1024**3
CAPS = native_suite.CAPS | {"wall_seconds":1200, "working_bytes":4*GIB, "owned_rss_bytes":3*GIB,
                           "startup_ram_bytes":12*GIB, "startup_disk_bytes":12*GIB,
                           "job_commit_bytes":12*GIB, "log_review_bytes":512*MIB}
ENTRY = '''from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__import__("os").environ["CFAM_HOME"]) / "src"))
from ansys_simulation_agent.apdl_platform_phase6.native_structure import entry
if __name__ == "__main__":
    raise SystemExit(entry(ROOT))
'''


def compare_stage(raw, mesh, row, reference, number):
    fields, error = compare_apdl(raw, mesh, row, reference, number)
    live = np.asarray(row["active"])
    present = np.unique(mesh.connectivity[live])
    force = float(np.abs(fields.reactions).max())
    require(not row["released"] or force <= TOLERANCE["reaction_resultant_N"],
            "A released structural event retains support load")
    return fields, {"same_mesh_BBAR_max_abs":error,"max_support_reaction_N":force,
        "max_displacement_m":float(np.linalg.norm(fields.u[present],axis=1).max()),
        "same_mesh_FULL_max_abs":{k:float(np.max(np.abs(actual-reference[f"full_{stem}_{number}"][mask])))
            for k,stem,actual,mask in (("displacement_m","u",fields.u[present],present),
                ("stress_Pa","stress",fields.stress[live],live),
                ("elastic_strain","elastic",fields.elastic[live],live),
                ("reaction_N","reaction",fields.reactions[present],present))}}


def gauss_readback(reader, dpf, server, rst, mesh, stage, reference, number):
    """Compare all components of every active solid on native Gauss coordinates."""
    _, (_, stress, elastic, _) = reader.open_result(dpf, server, rst)
    ids = mesh.element_ids[stage.active]
    require(len(ids)>0, "Cannot certify a structural solve with an empty active domain")
    gaps = {}
    for name, key, field in (("stress_Pa","stress",stress), ("elastic_strain","elastic",elastic)):
        values = recover_gauss(reader.entity_data(field,ids,8,6))
        expected = reference[f"{key}_gauss_{number}"][stage.active]
        require(values.shape==expected.shape and np.isfinite(values).all(), "Unexpected native Gauss shape or values")
        limit = TOLERANCE[name]
        gaps[name] = float(np.abs(values-expected).max())
        require(gaps[name]<=limit, f"Native Gauss {name} differs from independent B-bar ({gaps[name]:.8g})")
    return gaps


def engine_bytes(suite_engine):
    source = coordinate_release.engine_bytes(suite_engine).decode("utf-8")
    return coordinate_release.edit(source, ((
        "from ansys_simulation_agent.apdl_platform_phase5_followup.native_checks import compare_stage",
        "from ansys_simulation_agent.apdl_platform_phase6.native_structure import compare_stage",
    ),), ENGINE)


def reader_bytes(original_pin):
    source = coordinate_release.worker_bytes(original_pin).decode("utf-8")
    return coordinate_release.edit(source, ((
        "from ansys_simulation_agent.apdl_platform_phase5_followup.native_checks import compare_stage",
        "from ansys_simulation_agent.apdl_platform_phase6.native_structure import compare_stage, gauss_readback",
    ), (
        '    response = {"header":head,"readback":readback}',
        '    readback["same_mesh_BBAR_gauss_max_abs"] = gauss_readback(reader, dpf, server, rst, mesh, stage, reference, number)\n'
        '    response = {"header":head,"readback":readback}',
    )), coordinate_release.WORKER)


def request(root, release):
    return native_suite.request(root,release) | {"coordinate_policy":coordinate_release.POLICY,
        "source_native_index_sha256":release["source_native_index_sha256"],"structural_spatial_limits":SPATIAL_LIMITS}


def verify(root):
    release = read_json(root/"OFFLINE_RELEASE.json")
    stages = release["expected_solves"]
    require(root==smp.CANDIDATES/NAME and release["case_id"]==NAME and release["version"]==VERSION
            and release["scope"]==SCOPE and release["status"]==STATUS and 1<=stages<=137
            and release["backend"]==baseline.BACKEND and release["resources"]==CAPS
            and release["science_thresholds"]==TOLERANCE and release["closeout_policy"]==native_suite.policy()
            and release["source_acceptance_policy"]==SOURCE and release["engineering_policy"]==smp.POLICY
            and release["coordinate_policy"]==coordinate_release.POLICY
            and release["python"]==str(Path(sys.executable).resolve())
            and release["MAPDL_launches"]==release["SOLVE_calls"]==0,"Inconsistent Phase 6 structural release")
    for path,pin in release["files"].items():
        verified_sha(path,pin)
    root_path=Path(release["source_native_evidence"])
    index_path=root_path/"NATIVE_EVIDENCE_SHA256_INDEX.json"
    verified_sha(index_path,release["source_native_index_sha256"])
    receipt = read_json(root_path/"BATCH_NATIVE_RECEIPT.json")
    native = receipt["claim"]
    thermal_release=smp.CANDIDATES/native_release_r2.NAME/"OFFLINE_RELEASE.json"
    verified_sha(thermal_release,native["binding"]["release_sha256"])
    require(receipt["scientific_status"]=="FULL_PROCESS_JOINT_SCIENCE_VERIFIED"
            and receipt["committed_steps"]==receipt["SOLVE_calls"]==91 and receipt["safe_drain"]
            and receipt["data_integrity"] and receipt["monitor_closed"] and not receipt["failures"],
            "Thermal source is not complete and safe to use")
    require((root/ENGINE).read_bytes()==engine_bytes((root/native_suite.ENGINE).read_bytes())
            and (root/coordinate_release.WORKER).read_bytes()==reader_bytes(
                release["files"][str(Path(structural_dpf.__file__).resolve())]),"Unexpected resident structural code")
    decks = root/"structural"
    master = decks/release["master"]
    models = [decks/f"hmdl{i:03}.inp" for i in range(1,stages+1)]
    require(set(decks.glob("*.inp"))=={master,*models}
            and all(str(p) in release["files"] for p in (master,*models)),"Unexpected structural decks")
    commands=master.read_text("ascii").splitlines()
    require(commands[-1]=="/EXIT,NOSAVE","The master must exit without rewriting protected databases")
    audit_commands(commands,[p.read_text("ascii").splitlines() for p in models])
    mesh,rows,_=decode_inputs(root)
    require(len(rows)==stages and len({r["event_id"] for r in rows})==stages
            and all(r["native_stage"]==k and any(r["active"]) and len(r["active"])==len(mesh.element_ids)
                    for k,r in enumerate(rows,1)),"Incomplete structural time/mesh identity")
    releases=[row for row in rows if row["role"] in {"BEFORE_RELEASE","AFTER_RELEASE"}]
    eligible=receipt["process_science"]["release_checks"][0]["eligible"]
    require(not releases if not eligible else len(releases)==2
            and [r["role"] for r in releases]==["BEFORE_RELEASE","AFTER_RELEASE"]
            and releases[0]["physical_time_s"]==releases[1]["physical_time_s"]=="12"
            and releases[0]["joint_sha256"]==releases[1]["joint_sha256"]
            and releases[0]["fixed"]!=releases[1]["fixed"],"Inconsistent native cooling and release events")
    return release


def build(evidence, index_sha256, spatial_review):
    evidence, spatial_review=project_path(evidence),project_path(spatial_review)
    thermal=smp.CANDIDATES/native_release_r2.NAME
    archive=CommittedProcess(thermal,evidence,index_sha256)
    review=read_json(spatial_review)
    z=review["coarsest_passing_z"]
    require(review["source_native_index_sha256"]==archive.identity and review["thresholds"]==SPATIAL_LIMITS
            and z in {2,4,8},"A passing source-derived thickness comparison is required before signing")
    pair,=(p for p in review["comparison_pairs"] if p["from_z"]==z)
    require(pair["passing"] and all(row["passing"] for row in pair["events"]),"Thickness resolution must pass every matching event")
    grid = next(p for p in review["grids"] if p["z_children_per_parent"]==z)
    independent = spatial_review.parent/f"z{z:02d}"
    verified_sha(independent/"STRUCTURAL_EVENT_GRAPH.json",grid["events_sha256"])
    verified_sha(independent/"STRUCTURAL_REFERENCE.npz",grid["reference_sha256"])
    root=smp.CANDIDATES/NAME
    template=smp.CANDIDATES/refined_laminate.NAME
    require(not root.exists(),"Use a new release directory")
    verified_sha(template/"OFFLINE_RELEASE.json",TEMPLATE_RELEASE_SHA256)
    old=refined_laminate.verify(template)
    model_dir=spatial_review.parent/"selected_native_inputs"
    graph=structural_transfer.prepare_committed(archive,model_dir,(2,2,z),emit=True)
    rows=read_json(model_dir/"STRUCTURAL_NATIVE_ROWS.json")
    recorded=read_json(independent/"STRUCTURAL_EVENT_GRAPH.json")
    require(recorded["events"]==graph["events"] and graph["structural_solve_slots"]==len(rows)>0,
            "Recompiled structural states differ from the verified resolution study")
    mesh=split_hex8(archive.mesh,(2,2,z)).mesh
    weights=Projection(mesh,"gauss8").volume_m3
    require(np.allclose(weights,mesh.volume_m3[:,None]/8,rtol=1e-12,atol=0.),
            "Native element averaging requires equal-volume quadrature points")
    arrays={k:getattr(mesh,k) for k in ("node_ids","node_xyz_m","element_ids","connectivity","material_ids","regions",
                                       "axes","volume_m3","first_active_step")}
    with np.load(model_dir/"STRUCTURAL_REFERENCE.npz",allow_pickle=False) as source:
        for i in range(1,len(rows)+1):
            for stem in ("u","stress","elastic","reaction"):
                for prefix in ("", "full_"):
                    var=f"{prefix}{stem}_{i}"
                    value=source[var]
                    if stem in {"stress","elastic"}:
                        if not prefix:
                            arrays[f"{stem}_gauss_{i}"]=value
                        value=value.mean(axis=1)
                    arrays[var]=value
    responses=[SimpleNamespace(mechanical_active=np.asarray(row["active"]),
                 fixed={int(k):v for k,v in row["fixed"].items()},role=row["role"]) for row in rows]
    master=driver(mesh,responses)+["/EXIT,NOSAVE"]
    models=[model_dir/name for name in graph["unsigned_model_decks"]]
    audit_commands(master,[p.read_text("ascii").splitlines() for p in models])
    root.mkdir(exist_ok=False)
    decks=root/"structural"
    decks.mkdir()
    (root/"config").mkdir()
    (root/"config/ack_case.toml").write_bytes(f"[numerical]\nmax_steps = {len(rows)}\n".encode("ascii"))
    (root/"batch_entry.py").write_text(ENTRY,encoding="ascii",newline="\n")
    for name in ("atomic_ack.py",native_suite.ENGINE):
        shutil.copyfile(template/name,root/name)
    for model in models:
        shutil.copyfile(model,decks/model.name)
    master_name="structural_batch.inp"
    (decks/master_name).write_text("\n".join(master)+"\n",encoding="ascii",newline="\n")
    (root/ENGINE).write_bytes(engine_bytes((root/native_suite.ENGINE).read_bytes()))
    worker_source=str(Path(structural_dpf.__file__).resolve())
    (root/coordinate_release.WORKER).write_bytes(reader_bytes(old["files"][worker_source]))
    atomic_npz(root/"REFERENCE.npz",**arrays)
    study={"thermal_steps":graph["thermal_steps"],"source_native_index_sha256":archive.identity,
           "release_evidence":graph["release_evidence"],"nodes":len(mesh.node_ids),"elements":len(mesh.element_ids),
           "volume_m3":float(mesh.volume_m3.sum()),"subdivisions":[2,2,z],"native_solves":len(rows),
           "same_mesh_independent_formulations":["BBAR","FULL"],"spatial_review_sha256":sha_file(spatial_review),
           "worst_observed_relative_mesh_changes":pair["worst"],"scientific_source":SOURCE,
           "resource_basis":"Phase 5 three-event production wall time, file sizes and RSS scaled by event and mesh counts. Bounded raw log scanner and per-stage deadlines retained.",
           "deck_bytes":sum(p.stat().st_size for p in decks.iterdir()),"reference_bytes":(root/"REFERENCE.npz").stat().st_size}
    write_json(root/"STRUCTURAL_PROBE_PLAN.json",{"stages":rows,"study":study})
    local=Path(__file__).resolve().parent
    pins=old["files"].copy()
    for name in ("native_history.py","native_structure.py","native_release_r2.py","structural_transfer.py",
                 "solid_reference.py","subcells.py","replay.py"):
        pins[str(local/name)]=sha_file(local/name)
    for path in (template/"OFFLINE_RELEASE.json",thermal/"OFFLINE_RELEASE.json",thermal/"batch_entry.py",
                 evidence/"NATIVE_EVIDENCE_SHA256_INDEX.json",Path(archive.claim["path"]),spatial_review,
                 independent/"STRUCTURAL_EVENT_GRAPH.json",independent/"STRUCTURAL_REFERENCE.npz"):
        pins[str(path)]=sha_file(path)
    for name in ("BATCH_NATIVE_RECEIPT.json","JOINT_CONTRACT.json","LIFECYCLE.jsonl","JOB_EXIT.json"):
        p=evidence/name
        pins[str(p)]=archive.pins[str(p)]
    for name,pin in archive.pins.items():
        p=Path(name)
        if p.parent==archive.work and (p.name.startswith("joint") or p.name.startswith("check")):
            pins[name]=pin
    for path in root.rglob("*"):
        if path.is_file():
            pins[str(path)]=sha_file(path)
    release={"case":"phase6_process","case_id":NAME,"version":VERSION,"scope":SCOPE,"status":STATUS,
             "engineering_policy":smp.POLICY,"closeout_policy":native_suite.policy(),"backend":baseline.BACKEND,
             "source_acceptance_policy":SOURCE,"coordinate_policy":coordinate_release.POLICY,
             "source_native_index_sha256":archive.identity,"source_native_evidence":str(evidence),"resources":CAPS,
             "science_thresholds":TOLERANCE,"python":str(Path(sys.executable).resolve()),"expected_solves":len(rows),
             "MAPDL_launches":0,"SOLVE_calls":0,"master":master_name,"files":pins}
    write_json(root/"OFFLINE_RELEASE.json",release)
    write_json(root/"SINGLE_RUN_REQUEST.json",request(root,verify(root)))
    return root


def entry(root, options=None):
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan",action="store_true")
    mode.add_argument("--native-structure",action="store_true")
    parser.add_argument("--approval-file")
    parser.add_argument("--approval-sha256")
    parser.add_argument("--evidence-root")
    args=parser.parse_args(options)
    root=project_path(root)
    smp.configure(root)
    release=verify(root)
    if args.plan:
        result=request(root,release)
        require(result==read_json(root/"SINGLE_RUN_REQUEST.json"),"Approval request changed")
    else:
        grant=smp.approved_grant(root,release,args.approval_file,args.approval_sha256)
        require(grant.get("production_closeout_policy")==release["closeout_policy"]["name"]
                and grant.get("source_acceptance_policy")==SOURCE
                and grant.get("coordinate_policy_approval")==coordinate_release.POLICY and args.evidence_root,
                "Structural history requires a separate approval of the signed release and policies")
        spec=importlib.util.spec_from_file_location("signed_phase6_structure_engine",root/ENGINE)
        engine=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(engine)
        with smp.launch_lock():
            result=engine.run(root,release,grant,smp.Evidence(project_path(args.evidence_root)))
    print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))
    return 0 if args.plan or result["status"]=="NATIVE_STRUCTURE_AND_CLOSEOUT_VERIFIED" else 2
