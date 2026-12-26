"""Losslessly store material-point state without dense inert and unborn arrays."""

from dataclasses import asdict
from io import BytesIO
import json

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_platform_phase3.replay import atomic_npz
from ansys_simulation_agent.apdl_platform_phase4 import checkpoint


POINT_FIELDS = ("alpha","alpha_rate_s_inv","alpha_left","alpha_at_birth","reaction_energy_J_by_point")
ZERO_FIELDS = ("reaction_energy_J_by_point","mapped_hgen_W_m3","chemical_J_by_element")
SCHEMA = "V14_LOSSLESS_REACTIVE_ROWS_V1"


def state_budget(model, first, last, marks):
    count = len(model.conn)
    nodes = model.mesh.node_count
    birth = model.definition.first_active_step[model.reactive_cells]
    activity = np.cumsum(np.bincount(birth,minlength=model.steps+1))
    total = 0
    for step in range(first,last+1):
        # Full recovery points keep the original Phase 4 format. Other
        # POSTs store exactly the IDs and values of born, reactive elements.
        if step in marks:
            total += count*(5*8*8+8*3+1)+nodes*8+64*1024
        else:
            total += int(activity[step])*(5*8*8+2*8+4)+64*1024
    return total


def save(path, *, state, contract, accepted, coupler, reversible):
    if reversible:
        return checkpoint.save(path,state=state,contract=contract,accepted=accepted)
    expected = checkpoint.identity(contract)
    require(state.parent_identity==expected and state.step>0 and accepted.state is state
            and accepted.source and accepted.diagnostics,"压缩状态必须来自已接受的原生求解试算")
    selected = np.flatnonzero(state.active & coupler.reactive)
    absent = ~(state.active & coupler.reactive)
    values = {key:getattr(state,key) for key in ("alpha","alpha_rate_s_inv","alpha_at_birth","chemical_J_by_element")}
    values.update(alpha_left=accepted.alpha_left,reaction_energy_J_by_point=accepted.reaction_energy_J_by_point,
                  mapped_hgen_W_m3=accepted.mapped_hgen_W_m3)
    require(all(not values[key][absent].any() if key in ZERO_FIELDS else np.isnan(values[key][absent]).all()
                for key in values),"惰性或未出生域的原生化学状态非法")
    return atomic_npz(path,encoding=SCHEMA,reactive_indices=selected.astype("<u4"),
        metadata=json.dumps({"contract_sha256":expected,"step":state.step,"physical_time_s":str(state.time_s),
             "ledger":asdict(state.ledger),"thermal_source":accepted.source},allow_nan=False),
        **{key:array[selected] for key,array in values.items()})


def load(raw, *, field, clock, born_step, reactive, commit, packet):
    e = len(born_step)
    with np.load(BytesIO(raw),allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        require(metadata["step"]==clock.index and metadata["physical_time_s"]==str(clock.right_s)
                and metadata["contract_sha256"]==commit["contract_sha256"]
                and metadata["thermal_source"]=="MAPDL_TEMP_PRE_HGEN_VOLU_AND_NATIVE_SURFACE_POWER"
                and metadata["ledger"]==packet["cumulative"],"存档化学状态与正式原生账本不一致")
        indices = np.flatnonzero(reactive & field["active"])
        if "encoding" not in data.files:
            require(np.array_equal(data["temperature_K"],field["temperature_K"])
                    and np.array_equal(data["active"],field["active"]) and np.array_equal(data["born_step"],born_step),
                    "完整检查点的温度或活动域身份不同")
            return {key:data[key] for key in (*POINT_FIELDS,"born_step")}
        require(str(data["encoding"])==SCHEMA and data["reactive_indices"].dtype==np.dtype("<u4")
                and np.array_equal(data["reactive_indices"],indices) and not commit["native_checkpoint"],
                "稀疏化学索引不同或周期原生检查点丢失")
        restored = {"born_step":born_step}
        for key in POINT_FIELDS:
            values = data[key]
            require(values.shape==(len(indices),8) and values.dtype==np.float64 and np.isfinite(values).all(),
                    f"积分点位置或数值无效 {key}")
            array = np.full((e,8),0. if key in ZERO_FIELDS else np.nan)
            array[indices] = values
            restored[key] = array
        return restored
