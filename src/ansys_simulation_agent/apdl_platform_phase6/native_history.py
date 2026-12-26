"""Read exclusively committed native variable-clock states for structural coupling."""

from contextlib import closing
from dataclasses import dataclass
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase2 import state as journal
from ansys_simulation_agent.apdl_platform_phase3.history import require, verified_sha
from ansys_simulation_agent.apdl_platform_phase4 import checkpoint
from ansys_simulation_agent.apdl_platform_phase4.engine import JointState, Ledger
from ansys_simulation_agent.apdl_platform_phase5.history import Increment
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.evidence import read_json
from ansys_simulation_agent.apdl_platform_smp.surface_run import vector

from . import native_release, native_release_r2


@dataclass(frozen=True)
class ProcessFrame:
    increment: Increment
    applied_hgen_W_m3: np.ndarray
    reaction_energy_J_by_point: np.ndarray
    native_thermal_certificate: dict


class CommittedProcess:
    """A full native run journal with an independently selected final index pin."""

    def __init__(self, candidate, evidence, index_sha256):
        self.root, self.evidence = project_path(candidate), project_path(evidence)
        smp.configure(self.root)
        require(self.evidence.parent == smp.RUNS, "Use an official native evidence directory")
        index = self.evidence/"NATIVE_EVIDENCE_SHA256_INDEX.json"
        self.identity = verified_sha(index,index_sha256)
        self.pins = read_json(index)["files"]
        verifier = native_release_r2 if self.root.name == native_release_r2.NAME else native_release
        self.release = verifier.verify(self.root)
        run = self.evidence/"BATCH_NATIVE_RECEIPT.json"
        verified_sha(run,self.pins[str(run)])
        self.receipt = read_json(run)
        r, v = self.receipt, self.release
        expected = list(range(1,v["expected_solves"]+1))
        require(r["scientific_status"] == native_release.THERMAL_PASS and r["native_completion"] == "WINDOW_COMPLETE"
                and r["MAPDL_launches"] == 1 and r["SOLVE_calls"] == r["committed_steps"] == len(expected)
                and r["safe_drain"] is True and r["monitor_closed"] is True and r["data_integrity"] is True
                and r["resource_fault"] is None and not r["failures"]
                and all(r["progress"][key] == expected for key in
                        ("native_exported_step_numbers","scientifically_verified_steps","committed_POST_steps")),
                "Structure requires complete and safely released native joint thermal science")
        self.work = Path(r["work"])
        claim = Path(r["claim"]["path"])
        require(claim.parent == smp.CLAIMS and self.work.parent == storage.storage_paths().mapdl_run_root.resolve()
                and self.work == self.work.resolve(strict=True), "Native work or claim escaped the official registry")
        verified_sha(claim,r["claim"]["sha256"])
        binding = read_json(claim)
        self.release_sha = verified_sha(self.root/"OFFLINE_RELEASE.json",binding["release_sha256"])
        verified_sha(self.root/"batch_entry.py",binding["entry_sha256"])
        require(binding == r["claim"]["binding"] and binding["state"] == "START_OCCUPIED_NON_RELEASABLE"
                and binding["scope"] == v["scope"] and binding["version"] == v["version"]
                and binding["work"] == str(self.work) and binding["evidence_root"] == str(self.evidence),
                "The original consumed native thermal authorization does not bind the selected results")
        self.claim = r["claim"]
        self.case, self.coupler = native_release.load_model(self.root,self.release)
        self.contract = self.case.contract(self.coupler,v["model"]["payload_sha256"],v["code"])
        self.contract_sha = checkpoint.identity(self.contract)
        contract = self.evidence/"JOINT_CONTRACT.json"
        verified_sha(contract,self.pins[str(contract)])
        require(read_json(contract) == self.contract, "Physical clock or thermal input identity changed")
        events = self.evidence/"LIFECYCLE.jsonl"
        verified_sha(events,self.pins[str(events)])
        self.events = journal.ack_events(events)
        self.mesh = self.case.definition

    def frames(self):
        from windows_path_guard import RootLease

        model = self.case
        previous = self.coupler.initial(np.full(model.mesh.node_count,model.initial),self.contract_sha)
        parent_sha = None
        rows = model.rows()
        with closing(RootLease(self.work)) as guard:
            for frame in model.process.intervals:
                step, tag = frame.index,model.tag(frame.index)
                name = f"joint_commit{tag}.json"
                item = self.work/name
                pin = self.pins[str(item)]
                status = guard.check(item)
                doc = json.loads(journal.locked_read(guard,item,{"sha256":pin,"identity":status.identity,"bytes":status.size}))
                native = doc["native_POST"]
                require(doc["status"] == "POST_ACK_COMMITTED" and doc["physical_step"] == native["step"] == step
                        and doc["physical_time_s"] == str(frame.right_s) and doc["contract_sha256"] == self.contract_sha
                        and doc["creator_release_sha256"] == self.release_sha and doc["parent_commit_sha256"] == parent_sha
                        and native["claim"] == {k:self.claim[k] for k in ("path","sha256","identity")}
                        and native["work"] == str(self.work) and tuple(native["work_identity"]) == guard.root.identity,
                        "Only the actual verified and contiguous native joint thermal history can be transferred")
                for phase in ("PRE","POST"):
                    filename = f"g{phase.lower()}{tag}.ok"
                    event = self.events[step,phase]
                    proof = native["files"][filename]
                    require(proof["role"] == f"PUBLISHED_{phase}_ACK"
                            and event["sha256"] == proof["sha256"] and event["identity"] == proof["identity"]
                            and event["final"] == str(self.work/filename),
                            "Strict predecessor PRE/POST publication is missing")
                    require(self.read(guard,filename,proof).strip() == b"BALLOW=1", "ACK contents changed")
                fields_name = f"joint{tag}.npz"
                raw = self.read(guard,fields_name,doc["joint_state"])
                with np.load(BytesIO(raw),allow_pickle=False) as bundle:
                    meta = json.loads(str(bundle["metadata"]))
                    values = {k:bundle[k] for k in checkpoint.ARRAYS}
                    alpha_start, hgen, reaction = (bundle[k] for k in
                        ("alpha_left","mapped_hgen_W_m3","reaction_energy_J_by_point"))
                require(meta["step"] == step and meta["physical_time_s"] == str(frame.right_s)
                        and meta["contract_sha256"] == self.contract_sha and meta["contract"] == self.contract
                        and meta["thermal_source"] == "MAPDL_TEMP_PRE_HGEN_VOLU_AND_NATIVE_SURFACE_POWER",
                        "The archived state does not describe this native load")
                state = JointState(step,frame.right_s,**values,ledger=Ledger(**meta["ledger"]),
                                   parent_identity=self.contract_sha)
                checkpoint.validate_state(state,self.coupler)
                ledger = json.loads(self.read(guard,f"dual{tag}.json",native["files"][f"dual{tag}.json"]))
                source = self.read(guard,f"t{tag}.txt",native["files"][f"t{tag}.txt"])
                live = self.read(guard,f"live{tag}.txt",native["files"][f"live{tag}.txt"])
                require(np.array_equal(vector(source,len(state.temperature_K)).view("<u8"),state.temperature_K.view("<u8"))
                        and np.array_equal(vector(live,len(state.active)),np.where(state.active,1.,-1.))
                        and ledger["physical_enthalpy_pass"] is True and ledger["cumulative"] == meta["ledger"]
                        and ledger["joint_state_sha256"] == doc["joint_state"]["sha256"]
                        and ledger["physical_time_s"] == doc["physical_time_s"],
                        "A joined commit cannot be matched to native TEMP, activity, or the scientific ledger")
                seed = model.physics.seed(previous.temperature_K,previous.active,frame)
                prepared = self.coupler.prepare(previous,frame.right_s,seed,frame.active)
                expected = self.coupler.chemistry(prepared,seed)
                require(np.array_equal(prepared.alpha_left,alpha_start,equal_nan=True)
                        and np.array_equal(expected.endpoint_alpha,state.alpha,equal_nan=True)
                        and np.array_equal(expected.hgen_W_m3,hgen) and np.array_equal(expected.energy_J_by_point,reaction),
                        "Native saved HGEN or chemistry does not reproduce the committed parent state")
                phase = ledger["pre_native_inputs"]
                native_hgen = vector(self.read(guard,f"nhgen{tag}.txt",phase["nhgen"]),len(state.active))
                native_volumes = vector(self.read(guard,f"nvol{tag}.txt",phase["nvol"]),len(state.active))
                require(not native_hgen[~(state.active & self.coupler.reactive)].any()
                        and np.allclose(native_hgen,hgen,rtol=self.coupler.policy.load_readback_relative,
                                        atol=self.coupler.policy.load_readback_abs_W_m3)
                        and math.isclose(float(native_hgen@native_volumes*prepared.dt_s),
                                         meta["last_increment"]["reaction_J"],rel_tol=1e-13,abs_tol=1e-15),
                        "Applied native HGEN does not reproduce the committed reaction heat ledger")
                interval = rows[step-1]
                if interval["release_at_right"]:
                    active_nodes = np.unique(model.definition.connectivity[state.active])
                    peak = float(state.temperature_K[active_nodes].max())
                    reactive = state.active & self.coupler.reactive
                    delta = float(np.max(state.alpha[reactive]-alpha_start[reactive],initial=0.))
                    require(ledger["release_eligibility"] == {"T_active_max_K":peak,"max_delta_alpha":delta,
                            "eligible":peak <= model.settings["release_max_K"]
                            and delta <= model.settings["release_max_delta_alpha"]},
                            "Native release decision does not reproduce the actual temperature and conversion")
                else:
                    require(ledger["release_eligibility"] is None, "Unexpected fixture release event")
                needed = {f"check{tag}.{e}" for e in ("db","rth")} if step in model.checkpoints else set()
                require(set(doc["native_checkpoint"]) == needed, "Wrong independent checkpoint set")
                for short in needed:
                    e = Path(short).suffix[1:]
                    proof = doc["native_checkpoint"][short]
                    dpf = ledger["checkpoint"]
                    require(dpf["readback"]["path_process_solid_topology_verified"] is True
                            and dpf["readback"]["physical_time_s"] == str(frame.right_s)
                            and dpf[e]["sha256"] == proof["sha256"], "The independent DPF checkpoint identity changed")
                    self.read(guard,short,proof,keep=False)
                joined = Increment(step,frame.left_s,frame.right_s,seed,state.temperature_K,state.active,
                    state.born_step,alpha_start,state.alpha,state.alpha_at_birth,state.alpha_rate_s_inv,
                    self.identity,pin,meta["ledger"])
                yield ProcessFrame(joined,native_hgen,reaction,ledger)
                previous, parent_sha = state,pin

    def read(self, lease, filename, proof, *, keep=True):
        item = self.work/filename
        require(item.parent == self.work and self.pins.get(str(item)) == proof["sha256"],
                "The native evidence source is not indexed")
        return journal.locked_read(lease,item,proof,keep=keep)
