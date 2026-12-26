"""Disk-backed independent comparison fields with bounded memory."""

from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict
import math

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_platform_phase4 import checkpoint
from ansys_simulation_agent.apdl_platform_phase6.native_model import LIMITS


FILES = {"temperature_K":"REFERENCE_T.npy", "zero_temperature_K":"REFERENCE_NO_FEEDBACK_T.npy", "alpha":"REFERENCE_ALPHA.npy"}


def sizes(model):
    thermal = model.steps*model.mesh.node_count*8+4096
    output = {"temperature_K":thermal}
    if model.feedback:
        output["zero_temperature_K"] = thermal
    reactive = int(model.reactive_cells.sum())
    if reactive:
        output["alpha"] = model.steps*reactive*8*8+4096
    return output


def _shape(model, key):
    return ((model.steps,int(model.reactive_cells.sum()),8) if key == "alpha" else
            (model.steps,model.mesh.node_count))


def build(model, directory, input_pin, code):
    selected = sizes(model)
    with ExitStack() as stack:
        fields = {}
        for key in selected:
            arr = np.lib.format.open_memmap(directory/FILES[key],mode="w+",dtype="<f8",shape=_shape(model,key))
            stack.callback(arr._mmap.close)
            fields[key] = arr
        coupler = model.coupler(input_pin)
        require(np.array_equal(coupler.reactive,model.reactive_cells),"固化参考与项目材料身份不同")
        contract = model.contract(coupler,input_pin,code)
        seed = np.full(model.mesh.node_count,model.start_temperature)
        state = coupler.initial(seed,checkpoint.identity(contract))
        if model.feedback:
            zero_coupler = model.coupler(input_pin,scheme="oneway")
            zero = zero_coupler.initial(seed,checkpoint.identity(model.contract(zero_coupler,input_pin,code)))
        else:
            zero = None
        maximum, local_energy, radiation, convection, signal, applied_hgen = -math.inf,0.,0.,0.,0.,0.
        for frame in model.process.intervals:
            def advance(controller, left):
                inc_seed = model.physics.seed(left.temperature_K,left.active,frame)
                model.require_temperature_domain(inc_seed,frame.active)
                pending = controller.prepare(left,frame.right_s,inc_seed,frame.active)
                solve = model.physics.prepare(frame,left.temperature_K,inc_seed)
                accepted = controller.advance(pending,lambda _step,heat,_ordinal:solve(heat))
                model.require_temperature_domain(accepted.state.temperature_K,frame.active)
                return accepted

            trial = advance(coupler,state)
            state = trial.state
            radiation += model.physics.last_boundary_energy["radiation_J"]
            convection += model.physics.last_boundary_energy["convection_J"]
            applied_hgen += trial.energy_increment.reaction_J
            index = frame.index-1
            fields["temperature_K"][index] = state.temperature_K
            if "alpha" in fields:
                fields["alpha"][index] = state.alpha[model.reactive_cells]
            live = np.unique(model.definition.connectivity[frame.active])
            maximum = max(maximum,float(state.temperature_K[live].max()))
            local_energy = max(local_energy,abs(trial.energy_increment.residual_J))
            if zero is not None:
                zero = advance(zero_coupler,zero).state
                fields["zero_temperature_K"][index] = zero.temperature_K
                signal = max(signal,float(np.max(np.abs(state.temperature_K[live]-zero.temperature_K[live]))))
        for arr in fields.values():
            arr.flush()
        limit = LIMITS["energy_abs_floor_J"]+LIMITS["cumulative_enthalpy_relative"]*model.energy_scale(state.ledger)
        require(abs(state.ledger.residual_J) <= limit,"独立全历程累计能量超限")
        insist = bool(model.doc["case_class"] == "validation" and model.feedback and applied_hgen > 0
                      and model.doc.get("verify_feedback_temperature_signal",False))
        if insist:
            require(signal > 2*LIMITS["global_active_temperature_abs_K"],"测试工况反应热信号低于预定温度分辨率")
        return {"coverage":"EVERY_PHYSICAL_INCREMENT","scheme":coupler.policy.scheme,
                "cumulative_energy_J":asdict(state.ledger),
                "convection_component_J":convection,"radiation_component_J":radiation,
                "combined_surface_loss_field":"convection_J", "maximum_step_enthalpy_residual_J":local_energy,
                "max_temperature_K":maximum,"maximum_active_HGEN_signal_K":signal,
                "resolved_feedback_signal_required":insist,"active_native_comparison_limits":LIMITS}


class AlphaReference:
    """The solver asks for a full-shape mask on an indexed reactive-only slab."""

    def __init__(self, values, indices, count):
        self.values,self.indices,self.count = values,indices,count

    def __getitem__(self, key):
        step,mask = key
        require(mask.shape==(self.count,) and mask.dtype==bool,"固化参考掩码与空间身份不同")
        active = np.flatnonzero(mask)
        if active.size==0:
            return np.empty((0,8),dtype=np.float64)
        columns = np.searchsorted(self.indices,active)
        require(self.values is not None and np.all(columns<len(self.indices))
                and np.array_equal(self.indices[columns],active),"试算请求了未参与反应的固化参考点")
        return self.values[step,columns]


@contextmanager
def locked(root, release):
    """Hold deny-write/delete file identities throughout reference use."""
    from windows_path_guard import RootLease
    from ansys_simulation_agent.apdl_bpr_r2.reader import protected_input
    from ansys_simulation_agent.apdl_platform_smp.evidence import read_handle

    files = release["reference_files"]
    with ExitStack() as stack:
        lease = stack.enter_context(closing(RootLease(root)))
        fields = {}
        protected = []
        indices = np.asarray(release["reference_alpha_element_offsets"],dtype=np.intp)
        for key, budget in files.items():
            path = root/FILES[key]
            handle, proof = stack.enter_context(protected_input(lease,path,budget))
            _, digest = read_handle(lease.api,handle,proof.size,retain_bytes=False)
            require(digest==release["files"][str(path)],"独立参考 SHA 不符")
            arr = np.load(path,allow_pickle=False,mmap_mode="r")
            stack.callback(arr._mmap.close)
            cap = release["resource_estimate"]
            shape = (release["window"]["global_steps"],len(indices),8) if key=="alpha" else (
                release["window"]["global_steps"],cap["nodes"])
            require(arr.shape==shape and arr.dtype==np.dtype("<f8"),"独立参考时间或数据类型不符合签名")
            fields[key] = arr
            protected.append((path,proof.identity))
        fields.setdefault("zero_temperature_K",fields["temperature_K"])
        fields["alpha"] = AlphaReference(fields.get("alpha"),indices,release["resource_estimate"]["elements"])
        try:
            yield fields
        finally:
            require(all(lease.check(path).identity==pin for path,pin in protected),"独立参考的文件身份已改变")
