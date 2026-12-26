"""Use the existing guarded PRE/POST protocol on a variable physical clock."""

from dataclasses import asdict
import math
import os
import time

import numpy as np

from ansys_simulation_agent.apdl_bpr_r2.supervisor import BprSupervisor
from ansys_simulation_agent.apdl_bpr_r3.worker import result_header
from ansys_simulation_agent.apdl_platform_phase2 import state as journal
from ansys_simulation_agent.apdl_platform_phase2.decks import CLOCKS
from ansys_simulation_agent.apdl_platform_phase2.native import clock_vector, result_stamp
from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_platform_phase4 import checkpoint
from ansys_simulation_agent.apdl_platform_phase4.engine import ThermalTrial
from ansys_simulation_agent.apdl_platform_phase4.solids import hgen_input, load_energy_from_commands
from ansys_simulation_agent.apdl_platform_smp.evidence import read_closed, write_json
from ansys_simulation_agent.apdl_platform_smp.surface import num, save_lines
from ansys_simulation_agent.apdl_platform_smp.surface_run import vector

from .native_model import LIMITS


class ProcessWindow(BprSupervisor):
    """Use BPR's publication gate with a path-specific state and energy audit."""

    def __init__(self, model, work, rows, limit, logs, worker, release, release_sha, coupler, contract, reference):
        self.case, self.work, self.rows, self.limit = model, work, rows, limit
        require(len(rows) == model.steps == limit.max_steps, "ACK does not bind the exact variable clock")
        self.logs, self.reader = logs, worker
        self.release, self.release_sha = release, release_sha
        self.coupler, self.contract, self.reference = coupler, contract, reference
        self.joint = coupler.initial(np.full(model.mesh.node_count, model.initial), checkpoint.identity(contract))
        self.pending = self.prepared = self.pre_receipt = self.deadline = None
        self.marker_identities = {}
        self.exported_steps = set()
        self.receipts, self.records, self.times, self.recovery_points = [], [], [], []
        self.phase, self.step, self.last = "PRE", 1, model.steps
        self.launch_claim = None

    def publish_seed(self, monitor):
        """Publish the actual IC and HGEN only after the previous joint commit."""
        if self.step > self.last:
            return
        tag = self.case.tag(self.step)
        frame = self.case.interval(self.step)
        parent = self.joint
        require(parent.step + 1 == self.step and parent.time_s == frame.left_s
                and len(self.records) == parent.step,
                "Dynamic input needs the preceding formally committed thermal–cure state")
        self.current = frame.active
        self.seed = self.case.physics.seed(parent.temperature_K,parent.active,frame)
        prepared = self.coupler.prepare(parent,frame.right_s,self.seed,frame.active)
        chemical = self.coupler.chemistry(prepared,prepared.seed_K)
        intended = chemical.hgen_W_m3
        commands = hgen_input(self.case.definition,frame.active,intended)
        _, energy = load_energy_from_commands(commands,self.case.definition,prepared.dt_s)
        require(math.isclose(energy, float(self.case.definition.volume_m3@intended*prepared.dt_s),
                             rel_tol=2e-14,abs_tol=1e-15), "The reaction deck lost integrated input")
        data = {
            f"tunif{tag}.inp":[f"TUNIF,{num(self.seed.mean())}"],
            f"seed{tag}.inp":[f"IC,{i},TEMP,{num(T)}" for i,T in enumerate(self.seed,1)],
            f"hgen{tag}.inp":commands,
        }
        sources = {}
        for name, lines in data.items():
            path = self.work/name
            save_lines(path, lines)
            sources[name] = monitor.publish(path, "STATE_DERIVED_NATIVE_INPUT")
        self.prepared = (prepared, chemical, intended, sources)
        monitor.lifecycle_event("JOINT_INPUT_PREPARED", physical_step=self.step, parent_step=parent.step,
                                parent_commit=self.records[-1]["commit_sha256"] if self.records else None,
                                left_s=str(frame.left_s), right_s=str(frame.right_s), HGEN_J=energy)
        ready = self.work/f"gseed{tag}.ok"
        monitor.check()
        journal.atomic_bytes(ready,b"P6READY=1\n")
        monitor.publish(ready,"ATOMIC_JOINT_INPUT_READY")

    def load_vector(self, monitor, name, count, role):
        path = self.work/name
        raw, pin = read_closed(path,self.work)
        values = vector(raw,count)
        return values, monitor.publish(path,role,pin["sha256"],pin["identity"])

    def accept_pre(self, monitor, path, data, pin):
        super().accept_pre(monitor,path,data,pin)
        step, _, intended, _ = self.prepared
        require(step.parent is self.joint and step.index == self.step, "PRE uses an uncommitted parent")
        tag, n = self.case.tag(self.step), len(self.case.conn)
        native = {q:self.load_vector(monitor,f"{q}{tag}.txt",n,"NATIVE_PRE_MATERIAL_OR_LOAD")
                  for q in ("mat","esys","nhgen","nvol")}
        require(np.array_equal(native["mat"][0],self.case.definition.material_ids)
                and np.array_equal(native["esys"][0],self.case.orientation.coordinate_ids),
                "Native material and fibre orientation IDs disagree with the signed mesh")
        hgen, volume = (native[q][0] for q in ("nhgen","nvol"))
        self.coupler.verify_thermal(step, ThermalTrial(self.step,step.right_s,step.seed_K,hgen,volume,
                                                       0.,0.,0.,0.,"MAPDL_PRE"), intended)
        self.native = native
        self.stamp_before = result_stamp(monitor)

    def read_checkpoint(self, monitor, row, temperature):
        tag = row["tag"]
        rth, db = (self.work/f"check{tag}.{ext}" for ext in ("rth","db"))
        rp, dp = monitor.publish(rth,"CHECKPOINT_RTH"), monitor.publish(db,"CHECKPOINT_DB")
        frame = self.case.interval(self.step)
        actual, proof = self.reader.read(rth,rp,nodes=self.case.mesh.node_count,
            elements=len(self.case.conn)+row["face_count"], native_time=float(frame.right_s-frame.left_s),
            deadline=self.deadline, database=db, db_pin=dp)
        require(np.array_equal(actual.view("<u8"),temperature.view("<u8"))
                and proof.get("path_process_solid_topology_verified") is True,
                "DPF did not prove the RTH temperature and frozen solid mesh identities")
        return {"rth":rp, "db":dp, "readback":proof | {
            "physical_step":self.step, "physical_time_s":str(frame.right_s), "live_source":self.pre_receipt}}

    def surface_integrals(self, monitor, frame, temp):
        surfaces = self.case.surfaces(frame)
        tag = self.case.tag(self.step)
        flow, rate_pin = self.load_vector(monitor,f"flux{tag}.txt",len(surfaces),"NATIVE_SURF152_HFCTOT")
        area, area_pin = self.load_vector(monitor,f"area{tag}.txt",len(surfaces),"NATIVE_SURF152_AREA")
        expected_area = np.asarray([item[2].area_m2 for item in surfaces])
        require(np.allclose(area,expected_area,rtol=LIMITS["surface_area_relative"],atol=0.),
                "Material activity or SURF152 facet areas differ")
        rates = np.array([val*a if kind == 3 else val*a*(temp[np.asarray(face.node_ids)-1].mean()-self.case.initial)
                          for (_,kind,face,val),a in zip(surfaces,expected_area,strict=True)])
        require(np.allclose(flow,rates,rtol=LIMITS["surface_rate_relative"],atol=LIMITS["surface_rate_abs_W"]),
                "Native signed laser or film result integral disagrees with the physical face load")
        laser = [i for i,(_,kind,_,_) in enumerate(surfaces) if kind == 3]
        film = [i for i,(_,kind,_,_) in enumerate(surfaces) if kind == 2]
        dt = float(frame.right_s-frame.left_s)
        return (math.fsum(flow[laser])*dt, math.fsum(flow[film])*dt,
                {"native_heat_rate":rate_pin,"native_area":area_pin,
                 "native_max_rate_error_W":float(np.max(np.abs(flow-rates)))})

    def accept_post(self, monitor, path, data, pin, row):
        started = time.monotonic()
        tag = row["tag"]
        frame = self.case.interval(self.step)
        dt = float(frame.right_s-frame.left_s)
        prepared, chemical, intended, inputs = self.prepared
        temp = vector(data,self.case.mesh.node_count)
        self.exported_steps.add(self.step)
        require(self.pre_receipt is not None and frame.right_s == prepared.right_s,
                "POST does not match the verified PRE and physical clock")
        sample = clock_vector(monitor,self.work/f"clock{tag}.txt",len(CLOCKS)+1,times=len(CLOCKS))
        require(sample[-1] == self.release["backend"]["threads"], "Wrong native SMP thread count")
        stamp = result_stamp(monitor)
        require(stamp is not None and stamp[2] > 0 and stamp != self.stamp_before,
                "The rolling RTH was not freshly written")
        head = result_header(monitor.work/"p2rolling.rth")
        require(result_stamp(monitor) == stamp and (head["PrecKey"],head["nsets"],head["nnod"],head["nelm"]) ==
                (0,1,self.case.mesh.node_count,len(self.case.conn)+row["face_count"]),
                "Wrong step header in the rolling binary64 RTH")
        check = self.read_checkpoint(monitor,row,temp) if row["checkpoint"] else None
        read_done = time.monotonic()
        laser, film, surfaces = self.surface_integrals(monitor,frame,temp)
        hgen, volume = (self.native[q][0] for q in ("nhgen","nvol"))
        heat = self.case.physics
        old = heat.lump(self.joint.active)
        born = heat.lump(frame.born)
        ambient = self.case.initial
        birth = float(np.dot(born,self.seed-ambient))
        stored = float(np.dot(old+born,temp-ambient))
        storage_increment = stored-float(np.dot(old,self.joint.temperature_K-ambient))
        trial = ThermalTrial(self.step,frame.right_s,temp,hgen,volume,laser,birth,film,storage_increment,
                             "MAPDL_TEMP_PRE_HGEN_VOLU_AND_NATIVE_SURFACE_POWER")
        expected = heat.prepare(frame,self.joint.temperature_K,self.seed)(hgen)
        live_nodes = np.unique(self.case.definition.connectivity[frame.active])
        local = float(np.abs(temp[live_nodes]-expected.temperature_K[live_nodes]).max())
        global_error = float(np.abs(temp[live_nodes]-self.reference["temperature_K"][self.step-1,live_nodes]).max())
        delta_zero = float(np.abs(temp[live_nodes]-self.reference["zero_temperature_K"][self.step-1,live_nodes]).max())
        require(local <= LIMITS["local_active_temperature_abs_K"]
                and global_error <= LIMITS["global_active_temperature_abs_K"],
                f"Temperature differs from the like-discretized reference by {local:.7g} K locally, {global_error:.7g} K globally")
        accepted = self.coupler.finish(prepared,trial,chemical,intended,
            ({"trial":1,"mode":"explicit","max_active_local_reference_abs_K":local,
              "max_active_global_reference_abs_K":global_error},))
        state, total = accepted.state, accepted.state.ledger
        reactive = frame.active & self.coupler.reactive
        alpha_bound = float(np.abs(state.alpha[reactive]-self.reference["alpha"][self.step-1,reactive]).max(initial=0.))
        require(alpha_bound <= LIMITS["global_active_alpha_abs"], f"Gauss8 cure differs by {alpha_bound:.7g}")
        floor = LIMITS["energy_abs_floor_J"]
        denom = total.laser_J+total.reaction_J+abs(total.birth_J)
        energy_limit = LIMITS["cumulative_enthalpy_relative"]
        require(abs(total.residual_J) <= floor+energy_limit*denom, "Cumulative sensible enthalpy failed")
        alpha_step = float(np.max(state.alpha[reactive]-accepted.alpha_left[reactive],initial=0.))
        max_T = float(temp[live_nodes].max())
        release = None
        if row["release_at_right"]:
            release = {"T_active_max_K":max_T, "max_delta_alpha":alpha_step,
                       "eligible":max_T <= self.case.settings["release_max_K"]
                       and alpha_step <= self.case.settings["release_max_delta_alpha"]}
        monitor.publish(path,"NATIVE_POST_TEMPERATURE",pin["sha256"],pin["identity"])
        field = self.work/f"field{tag}.npz"
        with field.open("xb") as stream:
            np.savez_compressed(stream,temperature_K=temp,seed_K=self.seed,active=frame.active,born=frame.born,
                               physical_time_s=str(frame.right_s),interval_left_s=str(frame.left_s),
                               source_sample_time_s=row["source_sample_s"])
        field_pin = monitor.publish(field,"PUBLISHED_SCIENTIFIC_EVIDENCE")
        statefile = self.work/checkpoint.name(state)
        state_pin = checkpoint.save(statefile,state=state,contract=self.contract,accepted=accepted)
        monitor.publish(statefile,"PREPARED_JOINT_MATERIAL_STATE",state_pin)
        ledger = {"step":self.step,"field_sha256":field_pin["sha256"],"joint_state_sha256":state_pin,
                  "physical_enthalpy_pass":True,"physical_time_s":str(frame.right_s),"native_local_dt_s":str(frame.right_s-frame.left_s),
                  "active_elements":int(frame.active.sum()),"born_elements":int(frame.born.sum()),"max_active_T_K":max_T,
                  "global_alpha_difference":alpha_bound,"pre_native_inputs":{k:v[1] for k,v in self.native.items()},
                  "state_derived_input_pins":inputs,"native_surfaces":surfaces,"checkpoint":check,
                  "native_RTH_header":head,"observed_SMP_threads":int(sample[-1]),
                  "release_eligibility":release,"cumulative":asdict(total),"increment":asdict(accepted.energy_increment),
                  "increment_residual_J":accepted.energy_increment.residual_J,"cumulative_residual_J":total.residual_J,
                  "temperature_comparison":accepted.diagnostics[0],
                  "max_active_difference_to_independent_zero_HGEN_K":delta_zero,
                  "native_laser_vs_planned_J":laser-row["laser_energy_J"]}
        ledger_path = self.work/f"dual{tag}.json"
        write_json(ledger_path,ledger)
        monitor.publish(ledger_path,"PUBLISHED_SCIENTIFIC_EVIDENCE")
        self.receipts.append(ledger)
        self.pending = accepted
        return {"step":self.step,"pre_ack_to_post_export_s":started-self.pre_ack_ready,
                "result_read_and_verification_s":read_done-started,
                "science_and_publication_s":time.monotonic()-read_done,"next_seed_prepare_s":0.,
                "DPF_checkpoint":check is not None}

    def final_science(self):
        require(len(self.records) == self.last and len(self.receipts) == self.last
                and self.joint.step == self.last and len(self.recovery_points) == len(self.case.checkpoints),
                "Full process science needs every joint POST and independent checkpoint")
        maximum = max(r["max_active_difference_to_independent_zero_HGEN_K"] for r in self.receipts)
        require(maximum > 2*LIMITS["global_active_temperature_abs_K"],
                "The HGEN signal is not separated from the signed full-history temperature tolerance")
        return {"native_process_steps":self.last,"final_physical_time_s":str(self.joint.time_s),
                "maximum_active_difference_to_zero_HGEN_reference_K":maximum,
                "cumulative_energy_J":asdict(self.joint.ledger),
                "release_checks":[r["release_eligibility"] for r in self.receipts if r["release_eligibility"] is not None]}

    def poll(self, monitor):
        step = self.step
        done = super().poll(monitor)
        if self.step != step:
            require(self.pending is not None and self.pending.state.step == step, "POST lacks a prevalidated joint state")
            state = self.pending.state
            tag = self.case.tag(step)
            record = journal.committed_record(monitor,self.case,step,self.launch_claim)
            proof = journal.published(monitor,checkpoint.name(state))
            native = ({f"check{tag}.{e}":journal.published(monitor,f"check{tag}.{e}") for e in ("db","rth")}
                      if step in self.case.checkpoints else {})
            manifest = self.work/f"joint_commit{tag}.json"
            payload = journal.encode({"status":"POST_ACK_COMMITTED","physical_step":step,
                     "physical_time_s":str(state.time_s),"contract_sha256":checkpoint.identity(self.contract),
                     "creator_release_sha256":self.release_sha,"joint_state":proof,
                     "native_checkpoint":native,"native_POST":record,
                     "parent_commit_sha256":self.records[-1]["commit_sha256"] if self.records else None})
            monitor.check()
            monitor.event_stream.flush()
            os.fsync(monitor.event_stream.fileno())
            journal.atomic_bytes(manifest,payload)
            commit = monitor.publish(manifest,"COMMITTED_VARIABLE_CLOCK_JOINT_STATE",journal.digest(payload))
            self.records.append(record | {"commit_sha256":commit["sha256"]})
            if native:
                self.recovery_points.append({"step":step,"path":str(manifest),**commit})
            self.joint, self.pending = state, None
            self.publish_seed(monitor)
        return done
