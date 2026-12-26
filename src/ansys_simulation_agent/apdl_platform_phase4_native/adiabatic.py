"""Bounded native trial sequencing for the archived uniform adiabatic benchmark."""

from dataclasses import asdict, replace
from fractions import Fraction
import time

import numpy as np
from scipy.integrate import solve_ivp

from ansys_simulation_agent.apdl_bpr_r3.channel import atomic_bytes
from ansys_simulation_agent.apdl_bpr_r3.progress import native_counts
from ansys_simulation_agent.apdl_platform_phase2.state import encode
from ansys_simulation_agent.apdl_platform_phase3.history import Mesh, require
from ansys_simulation_agent.apdl_platform_phase3.material import load_card
from ansys_simulation_agent.apdl_platform_phase3.replay import Projection
from ansys_simulation_agent.apdl_platform_phase4 import checkpoint
from ansys_simulation_agent.apdl_platform_phase4.engine import Coupler, CouplingNotConverged, Policy, ThermalTrial
from ansys_simulation_agent.apdl_platform_phase4.solids import hgen_input
from ansys_simulation_agent.apdl_platform_smp.evidence import read_closed
from ansys_simulation_agent.apdl_platform_smp.surface import num, save_lines
from ansys_simulation_agent.apdl_platform_smp.surface_run import vector

from .hgen_readback import mask_input


def load_model(root, release):
    spec = release["trial_plan"]
    with np.load(root/"thermal/mesh.npz", allow_pickle=False) as src:
        n, e = len(src["coordinates_m"]), len(src["connectivity"])
        require(src["initially_active"].all() and (src["first_birth_s"] == 0).all()
                and set(src["material_ids"]) == {"deposit"} and set(src["region_ids"]) == {"substrate"},
                "The sealed adiabatic topology and material assignment changed")
        mesh = Mesh(np.arange(1,n+1), src["coordinates_m"], np.arange(1,e+1), src["connectivity"]-1,
                    np.ones(e,dtype=np.int64), src["region_ids"], src["material_basis_global"],
                    src["cell_volume_m3"], np.zeros(e,dtype=np.int64))
    coupling, controls, mapping = Policy.load(root/"coupling.toml")
    card = load_card(root/"cure.toml", purpose="benchmark")
    binding, = card.regions.values()
    term = binding.law.model.arrhenius
    require(card.classification == "SYNTHETIC_BENCHMARK" and spec["Cp_J_kgK"] == 1000
            and binding.density_kg_m3 == 1000 and binding.initial_alpha == .2
            and binding.heat.composite_specific_enthalpy_J_kg == 200000
            and (term.pre_exponential_factor_s, term.activation_energy_J_mol) == (120.,16000.),
            "The synthetic reference no longer matches the card")
    return Coupler(Projection(mesh, mapping), card, coupling, controls)


def ode_endpoints(times, *, initial_K=300.):
    # The independent continuous reference uses only the bound adiabatic equation.
    def rhs(_, y):
        alpha, T = y
        rate = 120.*np.exp(-16000./(8.31446261815324*T))*(1.-alpha)
        return (rate, 200.*rate)
    sol = solve_ivp(rhs, (0., float(times[-1])), (.2, initial_K), t_eval=np.asarray(times,dtype=float),
                    method="DOP853", rtol=1e-13, atol=1e-14, max_step=.003)
    require(sol.success, "Independent adiabatic reference failed")
    return sol.y.T


def policy_for(coupler, specification):
    policy = replace(coupler.policy, **specification["policy"])
    return Coupler(coupler.points, coupler.card, policy, coupler.controls)


def energy_trial(coupler, spec, step, temperature, actual_hgen, volume, source):
    require(np.ptp(temperature) <= spec["max_native_spatial_spread_K"], "Uniform adiabatic trial developed a spatial gradient")
    seed = coupler.points.temperatures(step.seed_K)
    ending = coupler.points.temperatures(temperature)
    # Uniform density/Cp are the unchanged V2.1 case. All integrated terms are in joules.
    delta = float(np.sum((ending-seed)*coupler.points.volume_m3)*1000.*spec["Cp_J_kgK"])
    return ThermalTrial(step.index, step.right_s, temperature, actual_hgen, volume,
                        0.,0.,0.,delta,source)


class AdiabaticTrialWindow:
    def __init__(self, work, monitor_logs, worker, release, coupler, contract):
        self.work = work
        self.logs = monitor_logs
        self.worker = worker
        self.release = release
        self.coupler = coupler
        self.contract = contract
        self.spec = release["trial_plan"]
        self.tick = Fraction(self.spec["tick_s"])
        self.last = release["expected_solves"]
        self.joint = coupler.initial(np.full(len(coupler.points.mesh.node_ids), self.spec["initial_K"]),
                                     checkpoint.identity(contract))
        self.trials = []
        self.records = []
        self.recovery_points = []
        self.rollback = None
        self.native_slots = 0
        self.pending_slot = None
        self.launch_claim = None

    def marker(self, monitor, job, name, content):
        deadline = time.monotonic() + self.release["resources"]["gate_seconds"]
        path = self.work/name
        while time.monotonic() < deadline:
            monitor.check()
            self.worker.require_alive()
            self.logs.live(monitor)
            require(job.exit_status(job.root.handle) is None, "MAPDL ended before producing a native trial")
            if path.exists():
                data, pin = read_closed(path, self.work, publication=content)
                if data is not None:
                    return monitor.publish(path, "NATIVE_TRIAL_PHASE_MARKER", pin["sha256"], pin["identity"])
            time.sleep(.025)
        raise TimeoutError(f"Native trial marker not committed: {name}")

    def ack(self, monitor, tag, phase):
        from atomic_ack import publish_ack
        deadline = time.monotonic() + self.release["resources"]["gate_seconds"]
        while not self.logs.live(monitor, force=True):
            monitor.check()
            require(time.monotonic() < deadline, "Unprocessed raw diagnostic data before native trial ACK")
        publish_ack(self.work, tag, phase, monitor, case_limit=self.limit)

    def vector(self, monitor, tag, prefix, n):
        path = self.work/f"{prefix}{tag}.txt"
        raw, pin = read_closed(path, self.work)
        row = vector(raw, n)
        proof = monitor.publish(path,"NATIVE_ADIABATIC_TRIAL_VECTOR",pin["sha256"],pin["identity"])
        return row, proof

    def native_trial(self, monitor, job, couple, step, source, iteration):
        require(step.parent is self.joint and self.native_slots < self.last, "Trial did not start from the committed parent or exhausted its budget")
        self.native_slots += 1
        slot = self.native_slots
        tag = f"{slot:03d}"
        mesh = couple.points.mesh
        prepared = {}
        for name, lines in (("seed",(f"IC,{i},TEMP,{num(value)}" for i,value in enumerate(step.seed_K,1))),
                            ("tunif", [f"TUNIF,{num(step.seed_K.mean())}"]),
                            ("hgen", hgen_input(mesh,step.active,source)), ("hmask", mask_input(mesh,source))):
            path = self.work/f"{name}{tag}.inp"
            save_lines(path,lines)
            prepared[name] = monitor.publish(path,"STATE_DERIVED_ADIABATIC_TRIAL_INPUT")
        request = self.work/f"rq{tag}.flag"
        atomic_bytes(request,encode({"slot": slot, "physical_step": step.index, "physical_time_s": str(step.right_s),
                     "trial": iteration, "committed_parent_step": self.joint.step, "clock_of_native_result": str(self.tick)}))
        monitor.publish(request,"ADIABATIC_TRIAL_REQUEST")
        if self.pending_slot is not None:
            self.ack(monitor,self.pending_slot,"POST")
            self.pending_slot = None
        self.marker(monitor,job,f"pre{tag}.flag",f"PRE_READY_{tag}")
        live, lp = self.vector(monitor,tag,"live",len(mesh.element_ids))
        require(np.array_equal(live,np.ones(len(mesh.element_ids))), "Adiabatic activity changed")
        hgen, hp = self.vector(monitor,tag,"nhgen",len(mesh.element_ids))
        vol, vp = self.vector(monitor,tag,"nvol",len(mesh.element_ids))
        pred = ThermalTrial(step.index, step.right_s, step.seed_K, hgen, vol,0.,0.,0.,0.,"MAPDL_TRIAL_PRE")
        couple.verify_thermal(step,pred,source)
        self.ack(monitor,slot,"PRE")
        self.marker(monitor,job,f"post{tag}.flag",f"POST_READY_{tag}")
        temp, tp = self.vector(monitor,tag,"t",len(mesh.node_ids))
        clocks, cp = self.vector(monitor,tag,"clock",3)
        require(clocks[0] == 1 and abs(clocks[1]-float(self.tick)) <= 1e-12
                and clocks[2] == self.release["backend"]["threads"], "Native result set, clock or SMP threads changed")
        rth,db = self.work/f"check{tag}.rth",self.work/f"check{tag}.db"
        rp = monitor.publish(rth,"PROTECTED_TRIAL_RTH")
        dp = monitor.publish(db,"PROTECTED_TRIAL_DB")
        native,independent = self.worker.read(rth,rp,nodes=len(mesh.node_ids),elements=len(mesh.element_ids),
            native_time=float(self.tick),deadline=time.monotonic()+self.release["resources"]["DPF_read_seconds"]+1,
            database=db,db_pin=dp)
        require(np.array_equal(native.view("<u8"),temp.view("<u8")), "Native trial TEMP and DPF result differ")
        trial = energy_trial(couple,self.spec,step,temp,hgen,vol,"MAPDL_DB_HGEN_VOLU_DPF_TRIAL")
        loaded = couple.verify_thermal(step,trial,source)
        record = {"native_slot": slot, "physical_step": step.index, "iteration": iteration,
                  "trial_time_s": str(step.right_s), "same_parent_step_for_every_trial": step.parent.step,
                  "parent_checkpoint_sha256": self.records[-1]["joint_state"]["sha256"] if self.records else None,
                  "trial_input": prepared, "output": {"HGEN":hp,"VOLU":vp,"LIVE":lp,"TEMP":tp,"clock":cp,"rth":rp,"db":dp},
                  "DPF":independent, "temperature_mean_K":float(temp.mean()), "reaction_J":loaded,
                  "confirmation": "NATIVE_TRIAL_COMPLETE_PENDING_COUPLED_ACCEPTANCE"}
        path = self.work/f"trial{tag}.json"
        atomic_bytes(path,encode(record))
        record["evidence"] = monitor.publish(path,"PROTECTED_NATIVE_TRIAL_EVIDENCE")
        self.trials.append(record)
        self.pending_slot = slot
        return trial

    def run_trials(self, monitor, job, limit):
        self.limit = limit
        count = len(self.spec["physical_steps"])
        reference = ode_endpoints([self.tick*i for i in range(1,count)])
        for i, event in enumerate(self.spec["physical_steps"],1):
            parent = self.joint
            prepared = self.coupler.prepare(parent, i*self.tick, parent.temperature_K, parent.active)
            couple = policy_for(self.coupler, event)
            backend = lambda step,hgen,iteration: self.native_trial(monitor,job,couple,step,hgen,iteration)
            try:
                accepted = couple.advance(prepared,backend)
            except CouplingNotConverged as error:
                require(event["outcome"] == "ROLLBACK" and i == count and self.joint is parent
                        and len(error.diagnostics) == event["policy"]["max_trials"],
                        "A required accepted physical step failed to converge")
                require(not (self.work/f"joint{i:03d}.npz").exists(), "Rejected trial altered a joint state")
                self.rollback = {"physical_step":i,"unchanged_parent_step":parent.step,
                                 "parent_joint_sha256":self.records[-1]["joint_state"]["sha256"],
                                 "parent_ledger":asdict(parent.ledger), "trial_diagnostics":error.diagnostics}
                path = self.work/f"rollback{i:03d}.json"
                atomic_bytes(path,encode(self.rollback))
                monitor.publish(path,"COUPLING_ROLLBACK_EVIDENCE")
                break
            require(event["outcome"] == "ACCEPT", "A deliberately nonconvergent case unexpectedly converged")
            state = accepted.state
            alpha_ref, temp_ref = reference[i-1]
            err_t = float(np.max(np.abs(state.temperature_K-temp_ref)))
            err_a = float(np.max(np.abs(state.alpha-alpha_ref)))
            require(err_t <= self.spec["continuous_temperature_abs_K"] and err_a <= self.spec["continuous_alpha_abs"],
                    "Accepted native result exceeds the independent coupled ODE error limits")
            pending = self.work/checkpoint.name(state)
            digest = checkpoint.save(pending,state=state,contract=self.contract,accepted=accepted)
            pin = monitor.publish(pending,"NATIVE_PHYSICAL_JOINT_STATE",digest)
            self.ack(monitor,self.pending_slot,"POST")
            self.pending_slot = None
            record = {"step": i, "physical_time_s": str(state.time_s), "native_accepted_slot": self.native_slots,
                      "state": "COUPLED_PHYSICAL_POST_COMMITTED", "joint_state":pin,
                      "source_trial": self.trials[-1]["evidence"],"convergence": accepted.diagnostics,
                      "error_from_ode_K":err_t,"error_from_ode_alpha":err_a,"cumulative":asdict(state.ledger)}
            manifest = self.work/f"joint_commit{i:03d}.json"
            atomic_bytes(manifest,encode(record))
            monitor.publish(manifest,"COMMITTED_ADIABATIC_COUPLED_INCREMENT")
            self.joint = state
            self.records.append(record)
        require(len(self.records) == count-1 and self.rollback is not None and self.native_slots <= self.last,
                "Incomplete coupled acceptance and intentional rollback sequence")
        # The solver is held by the final POST ACK until the rollback is durably present.
        stop = self.work/"stopwindow.flag"
        atomic_bytes(stop,b"ROLLBACK_RECORDED_AND_WINDOW_COMPLETE\n")
        monitor.publish(stop,"SIGNED_FINITE_WINDOW_STOP")
        self.ack(monitor,self.pending_slot,"POST")
        self.pending_slot = None

    def progress(self, monitor):
        native = native_counts(self.work/"batch2a.out",self.release["resources"]["log_review_bytes"],
                               lease=monitor.boundary,work_limit=self.release["resources"]["working_bytes"])
        return {**native,"committed_physical_steps":[item["step"] for item in self.records],
                "requested_native_trials":self.native_slots,"trial_exports_verified":len(self.trials),
                "intentional_rollback":self.rollback}
