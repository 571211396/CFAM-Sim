"""Attach one coupled explicit increment to the signed production POST protocol."""

from copy import copy
from dataclasses import asdict
import math
import os

import numpy as np

from ansys_simulation_agent.apdl_bpr_r3.supervisor import ResidentSupervisor
from ansys_simulation_agent.apdl_platform_phase2 import state as frozen_state
from ansys_simulation_agent.apdl_platform_phase2.native import ThermalWindow
from ansys_simulation_agent.apdl_platform_smp.evidence import read_closed
from ansys_simulation_agent.apdl_platform_smp.surface import save_lines
from ansys_simulation_agent.apdl_platform_smp.surface_run import SurfaceSupervisor, vector
from ansys_simulation_agent.apdl_platform_phase3.history import require

from . import checkpoint
from .engine import ThermalTrial
from .solids import hgen_input, load_energy_from_commands


class CoupledWindow(ThermalWindow):
    def __init__(self, case, work, rows, ack_limit, logs, worker, release, release_sha, coupler, contract):
        super().__init__(case, work, rows, ack_limit, logs, worker, release, release_sha)
        require(coupler.policy.scheme in {"explicit", "oneway"}, "This fixed-count native release accepts one trial per step")
        self.coupler, self.contract = coupler, contract
        self.joint = coupler.initial(self.previous, checkpoint.identity(contract))
        self.prepared = self.pending = self.next_prepared = None
        self.published_joint = None
        self.native_load = None

    def publish_seed(self, monitor):
        if self.step > self.last:
            return
        super().publish_seed(monitor)
        # The next seed can be staged from a proven trial but the job will not
        # enter the next setup before the predecessor's POST ACK.
        parent = self.pending.state if self.pending is not None else self.joint
        require(self.step == parent.step + 1, "Cure/thermal staging step differs")
        prepared = self.coupler.prepare(parent, self.case.dt*self.step, self.seed, self.current)
        chemical = self.coupler.chemistry(prepared, prepared.seed_K)
        request = (np.zeros_like(chemical.hgen_W_m3) if self.coupler.policy.scheme == "oneway"
                   else chemical.hgen_W_m3)
        commands = hgen_input(self.coupler.points.mesh, prepared.active, request)
        _, emitted = load_energy_from_commands(commands, self.coupler.points.mesh, prepared.dt_s)
        require(math.isclose(emitted, float(np.dot(request, self.case.volumes) * prepared.dt_s),
                             rel_tol=2e-14, abs_tol=1e-15), "Serialized HGEN differs from the mapped power")
        destination = self.work/f"hgen{self.case.tag(self.step)}.inp"
        # Frozen save_lines exclusively creates a closed file; the next native
        # /INPUT is protected by the predecessor ACK.
        save_lines(destination, commands)
        definition = (prepared, chemical, request, monitor.publish(destination, "SIGNED_STATE_DERIVED_HGEN"))
        if self.pending is None:
            self.prepared = definition
        else:
            self.next_prepared = definition

    def accept_pre(self, monitor, path, data, pin):
        super().accept_pre(monitor, path, data, pin)
        prepared, _, intended, _ = self.prepared
        require(prepared.parent is self.joint and prepared.index == self.step, "Unexpected pending reaction load")
        tag = self.case.tag(self.step)
        vectors = []
        for stem in ("nhgen", "nvol"):
            peer = self.work/f"{stem}{tag}.txt"
            raw, proof = read_closed(peer, self.work)
            values = vector(raw, len(intended))
            evidence = monitor.publish(peer, "NATIVE_PRE_HGEN_OR_VOLUME", proof["sha256"], proof["identity"])
            vectors.append((values, evidence))
        (hgen, hgen_proof), (volume, volume_proof) = vectors
        probe = ThermalTrial(self.step, prepared.right_s, prepared.seed_K, hgen, volume, 0., 0., 0., 0.,
                             "MAPDL_PRE_ELEM_HGEN_VOLU")
        applied = self.coupler.verify_thermal(prepared, probe, intended)
        self.native_load = hgen, volume, applied, hgen_proof, volume_proof

    def source_and_energy(self, row, temp):
        prepared, predicted, intended, input_pin = self.prepared
        hgen, volume, applied, hgen_pin, vol_pin = self.native_load
        previous = self.joint.ledger
        # Evaluate the existing centroid enthalpy, film, laser, ROI and capacity
        # on a scratch view. Including reaction input changes only the ledger's
        # right-hand source sum, not any frozen thermal term or sign convention.
        scratch = copy(self)
        scratch.source_J = previous.laser_J + previous.reaction_J + applied
        row_data = SurfaceSupervisor.source_and_energy(scratch, row, temp)
        stored = row_data["centroid_sensible_enthalpy_J"]
        native = ThermalTrial(self.step, prepared.right_s, temp, hgen, volume,
                              row_data["source_J"], row_data["birth_J"], row_data["theta1_convection_J"],
                              stored - previous.storage_J, "MAPDL_TEMP_AND_PRE_HGEN_VOLU")
        chemical = (self.coupler.chemistry(prepared, temp) if self.coupler.policy.scheme == "oneway"
                    else predicted)
        endpoint = self.coupler.chemistry(prepared, temp)
        mask = prepared.active & self.coupler.reactive
        diagnostics = {"trial": 1, "mode": self.coupler.policy.scheme,
                       "alpha_endpoint_diagnostic": float(np.max(np.abs(endpoint.endpoint_alpha[mask] -
                                                                           chemical.endpoint_alpha[mask]), initial=0)),
                       "chemical_delta_L1_J": float(np.abs(endpoint.energy_J_by_point -
                                                          chemical.energy_J_by_point).sum())}
        accepted = self.coupler.finish(prepared, native, chemical, intended, (diagnostics,))
        require(row_data["physical_enthalpy_pass"], "Frozen production centroid enthalpy gate failed")
        self.pending = accepted
        accepted_path = self.work/checkpoint.name(accepted.state)
        pin = checkpoint.save(accepted_path, state=accepted.state, contract=self.contract, accepted=accepted)
        self.published_joint = pin
        # Preserve pure thermal laser attribution while accounting for applied heat.
        row_data["source_cumulative_J"] = accepted.state.ledger.laser_J
        self.strict_science = scratch.strict_science
        self.source_J, self.birth_J, self.convection_J, self.capacity_J = (
            accepted.state.ledger.laser_J, scratch.birth_J, scratch.convection_J, scratch.capacity_J)
        self.film = scratch.film
        row_data["reaction"] = {"input": input_pin, "native_HGEN": hgen_pin, "native_VOLU": vol_pin,
                                "accepted_joint_sha256": pin, "cumulative": asdict(accepted.state.ledger),
                                "increment": asdict(accepted.energy_increment), "diagnostics": diagnostics}
        return row_data

    def accept_post(self, monitor, path, data, pin, row):
        report = super().accept_post(monitor, path, data, pin, row)
        monitor.publish(self.work/checkpoint.name(self.pending.state), "PREPARED_JOINT_MATERIAL_STATE",
                        self.published_joint)
        return report

    def poll(self, monitor):
        if self.step > self.last:
            return True
        step = self.step
        # Keep the entire frozen proof-and-ACK gate, then bind a genuinely
        # committed joint record. The pure-thermal recovery writer is skipped.
        ResidentSupervisor.poll(self, monitor)
        if self.step != step:
            require(self.pending is not None and self.pending.state.step == step, "POST lacks an accepted joint state")
            record = frozen_state.committed_record(monitor, self.case, step, self.launch_claim)
            statefile = self.work/checkpoint.name(self.pending.state)
            state_proof = frozen_state.published(monitor, statefile.name)
            require(state_proof["sha256"] == self.published_joint, "Joint state differs from the accepted archive")
            manifest = self.work/f"joint_commit{step:03d}.json"
            native = ({f"check{step:03d}.{ext}": frozen_state.published(monitor, f"check{step:03d}.{ext}")
                       for ext in ("db", "rth")} if step in self.checkpoints else {})
            joint = self.pending.state
            payload = frozen_state.encode({"status": "POST_ACK_COMMITTED", "physical_step": step,
                       "physical_time_s": str(joint.time_s), "creator_release_sha256": self.release_sha,
                       "contract_sha256": checkpoint.identity(self.contract), "native_checkpoint": native,
                       "next_seed_sha256": (frozen_state.next_seed_hashes(self.case, step+1, joint.temperature_K, joint.active)
                                            if native else {}),
                       "joint_state": state_proof, "native_POST": record})
            monitor.check()
            monitor.event_stream.flush()
            os.fsync(monitor.event_stream.fileno())
            frozen_state.atomic_bytes(manifest, payload)
            proof = monitor.publish(manifest, "COMMITTED_JOINT_CHECKPOINT", frozen_state.digest(payload))
            if native:
                self.recovery_points.append({"step": step, "path": str(manifest), **proof})
            self.records.append(record)
            self.joint = joint
            self.pending, self.native_load = None, None
            self.prepared, self.next_prepared = self.next_prepared, None
        return self.step > self.last
