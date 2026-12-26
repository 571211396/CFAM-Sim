"""Read a temperature/chemistry clock only from its signed native POSTs."""

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase3.replay import GAUSS8, HEX8
from ansys_simulation_agent.apdl_platform_phase5.history import Increment
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.surface_run import vector
from ansys_simulation_agent.apdl_workbench import project, results
from ansys_simulation_agent.apdl_workbench_v13 import result_cleanup

from . import joint_store, release


@dataclass
class Point:
    work: Path
    pins: dict
    record: dict
    ledger: dict


def authenticated_run(candidate, evidence, digest, *, structural=False):
    root, evidence = project_path(candidate),project_path(evidence)
    require(evidence.parent == smp.RUNS and not any((evidence/n).exists() for n in
            (result_cleanup.RECORD,"TEST_RESULTS_RETIREMENT_PENDING.json")),"结果不在原生记录库或已退役")
    index = evidence/result_cleanup.INDEX
    identity = verified_sha(index,digest.upper())
    indexed = project.load_json(index)
    receipt = evidence/"BATCH_NATIVE_RECEIPT.json"
    pins = indexed["files"]
    verified_sha(receipt,pins[str(receipt)])
    body = project.load_json(receipt)
    claim = body["claim"]
    path = project_path(claim["path"])
    require(path.parent==smp.CLAIMS,"缺少真实求解启动登记")
    verified_sha(path,claim["sha256"])
    binding = project.load_json(path)
    work = Path(binding["work"]).resolve(strict=True)
    release_sha = sha_file(root/"OFFLINE_RELEASE.json")
    require(binding==claim["binding"] and binding["release_sha256"]==release_sha
            and binding["entry_sha256"]==sha_file(root/"batch_entry.py")
            and binding["evidence_root"]==str(evidence) and binding["work"]==body["work"]
            and work.parent==storage.storage_paths().mapdl_run_root.resolve() and body["MAPDL_launches"]==1
            and body["data_integrity"] and body["monitor_closed"] and body["status"]==indexed["status"],
            "结果索引、受守卫工作区、发布和原始回执不一致")
    if structural:
        require(body.get("science")=="NATIVE_STRUCTURE_AND_INDEPENDENT_RST_VERIFIED","缺少原生结构科学记录")
    return root,evidence,identity,release_sha,pins,body,work


class Dataset:
    """Expose indexed commits without loading the process history into memory."""

    structural = False

    def __init__(self,candidate,evidence,digest,*,adapter=release):
        self.release = adapter.verify(candidate)
        (self.candidate,self.evidence,self.identity,self.release_sha,
         self.pins,self.receipt,self.work) = authenticated_run(candidate,evidence,digest)
        self.model,_ = adapter.load_model(self.candidate,self.release)
        self.key = self.release["case_id"]
        self.model_input_sha256 = self.release["model"]["payload_sha256"]
        self.count = self.receipt["committed_steps"]
        self.points = []
        require(type(self.count) is int and 0 < self.count <= self.model.steps,"原生运行没有已认证联合状态")
        self._append(1,self.count,self.work,self.pins,self.release_sha,None,self.model.checkpoints)
        self._metadata()

    def structure_pins(self):
        pins = {}
        for name in ("BATCH_NATIVE_RECEIPT.json","JOINT_CONTRACT.json","LIFECYCLE.jsonl","JOB_EXIT.json"):
            path = str(self.evidence/name)
            require(path in self.pins,"结构交接缺少热运行的正式回执或关闭证据")
            pins[path] = self.pins[path]
        pins[str(self.evidence/result_cleanup.INDEX)] = self.identity
        pins[self.receipt["claim"]["path"]] = self.receipt["claim"]["sha256"]
        for step,point in enumerate(self.points,1):
            tag = self.model.tag(step)
            for name in (f"field{tag}.npz",f"joint{tag}.npz",f"joint_commit{tag}.json",f"dual{tag}.json"):
                path = str(point.work/name)
                pins[path] = point.pins[path]
        return pins

    def _append(self, first, last, work, pins, release_sha, parent, marks):
        for step in range(first,last+1):
            tag = self.model.tag(step)
            commit = work/f"joint_commit{tag}.json"
            state = json.loads(read(commit,pins))
            packet = json.loads(read(work/f"dual{tag}.json",pins))
            expected = {f"check{tag}.{ext}" for ext in ("db","rth")} if step in marks else set()
            pair = state["native_checkpoint"]
            require(state["status"]=="POST_ACK_COMMITTED" and state["physical_step"]==packet["step"]==step
                    and state["creator_release_sha256"]==release_sha and state["parent_commit_sha256"]==parent
                    and Fraction(state["physical_time_s"])==self.model.interval(step).right_s
                    and set(pair)==expected and all(pins[str(work/n)]==p["sha256"] for n,p in pair.items())
                    and read(work/f"gpost{tag}.ok",pins).strip()==b"BALLOW=1"
                    and packet["physical_enthalpy_pass"],f"第 {step} 步缺少正式联合提交或检查点身份")
            self.points.append(Point(work,pins,state,packet))
            parent = pins[str(commit)]

    def _metadata(self):
        self.chain = [point.record for point in self.points]
        self.series = [point.ledger for point in self.points]
        status = self.receipt
        self.metadata = {"frames":self.count,"expected_frames":self.model.steps,
            "engineering":status["status"],"science":status["scientific_status"],
            "native_completion":status["native_completion"],"source_receipt":str(self.evidence/"BATCH_NATIVE_RECEIPT.json"),
            "release_sha256":self.release_sha,"evidence_index_sha256":self.identity,
            "structure_input_ready":bool(self.count==self.model.steps
                and self.model.doc.get("sequence",{}).get("structural_mode") in project.STRUCTURE_MODES
                and status["native_completion"]=="WINDOW_COMPLETE"
                and status["scientific_status"]=="FULL_PROCESS_JOINT_SCIENCE_VERIFIED"
                and status.get("safe_drain") and not status["failures"] and not status.get("resource_fault"))}

    def read(self,path):
        return read(path,self.pins)

    def read_applied_hgen(self,step):
        require(1<=step<=self.count,"该步尚未完成正式联合提交")
        point = self.points[step-1]
        path = point.work/f"nhgen{self.model.tag(step)}.txt"
        require(point.pins[str(path)]==point.ledger["pre_native_inputs"]["nhgen"]["sha256"],
                "实际 HGEN 的原生文件身份不同")
        values = vector(read(path,point.pins),len(self.model.definition.element_ids))
        require(not values[~self.model.interval(step).active].any(),"未活动单元带有原生 HGEN")
        return values

    def _arrays(self, step):
        require(1<=step<=self.count,"该步尚未正式提交")
        item,tag = self.points[step-1],self.model.tag(step)
        field,joint = (item.work/f"{name}{tag}.npz" for name in ("field","joint"))
        require(item.ledger["field_sha256"]==item.pins[str(field)]
                and item.record["joint_state"]["sha256"]==item.pins[str(joint)],"联合场和账本哈希不一致")
        with np.load(BytesIO(read(field,item.pins)),allow_pickle=False) as f:
            accepted = self.model.interval(step)
            require(np.array_equal(f["active"],accepted.active) and np.array_equal(f["born"],accepted.born)
                    and Fraction(str(f["physical_time_s"]))==accepted.right_s,"联合场、温度或物理时钟不一致")
            raw = {name:f[name] for name in ("temperature_K","seed_K","active")}
        birth = np.where(raw["active"],self.model.definition.first_active_step,-1)
        joint_data = joint_store.load(read(joint,item.pins),field=raw,clock=accepted,born_step=birth,
                                      reactive=self.model.reactive_cells,commit=item.record,packet=item.ledger)
        return raw,joint_data

    def frame(self,index):
        step = index+1
        field,joint = self._arrays(step)
        active = field["active"]
        mesh = self.model.definition
        temperature = field["temperature_K"]
        fields = {"temperature":results.Field(temperature,"node","K","温度",origin="ANSYS_NATIVE_RTH_AND_POST"),
                  "birth":results.Field(mesh.first_active_step,"element","1","首次活动步")}
        gradients = spatial_gradient(temperature,mesh.node_xyz_m,mesh.connectivity,active)
        fields["gradient_z"] = results.Field(gradients[:,:,2],"gauss8","K/m","厚度温度梯度",
                                             origin="HEX8_INTERPOLATED_NATIVE_TEMPERATURE")
        flux = np.full_like(gradients,np.nan)
        for mid,law in self.model.laws.items():
            cells = active & (mesh.material_ids==mid)
            axes = mesh.axes[cells]
            centroids = temperature[mesh.connectivity[cells]].mean(axis=1)
            local = np.einsum("edi,eqd->eqi",axes,gradients[cells])
            flux[cells] = -np.einsum("edi,eqi->eqd",axes,local*law.conductivities(centroids)[:,None,:])
        for i,axis in enumerate("xyz"):
            fields[f"q{axis}"] = results.Field(flux[:,:,i],"gauss8","W/m²",f"传导热流 {axis}",
                                             origin="FOURIER_CENTROID_MP_TABLE_AND_NATIVE_TEMPERATURE")
        if self.model.doc["mode"] in project.CURE_MODES:
            fields.update(alpha=results.Field(joint["alpha"],"gauss8","1","固化度",origin="COMMITTED_GAUSS8_CURE"),
                          alpha_rate=results.Field(joint["alpha_rate_s_inv"],"gauss8","s^-1","固化速率",origin="COMMITTED_GAUSS8_CURE"),
                          hgen=results.Field(self.read_applied_hgen(step),"element","W/m³","实际反应热源",
                                             origin="ANSYS_NATIVE_PRE_HGEN_READBACK"))
        point = self.points[index]
        return results.Frame(self.key,index,f"STEP_{step}",str(self.model.interval(step).right_s),
             "ANSYS_NATIVE_COMMITTED_POST",point.ledger["field_sha256"],mesh.node_xyz_m,mesh.connectivity,
             mesh.node_ids,mesh.element_ids,mesh.material_ids,mesh.axes,active,fields,None,point.ledger)

    def increments(self):
        require(self.metadata["structure_input_ready"],"结构需要完整且安全关闭的原生热化学提交链")
        for step,point in enumerate(self.points,1):
            field,chemistry = self._arrays(step)
            clock = self.model.interval(step)
            digest = point.pins[str(point.work/f"joint_commit{self.model.tag(step)}.json")]
            yield Increment(step,clock.left_s,clock.right_s,field["seed_K"],field["temperature_K"],field["active"],
                chemistry["born_step"],chemistry["alpha_left"],chemistry["alpha"],chemistry["alpha_at_birth"],
                chemistry["alpha_rate_s_inv"],self.identity,digest,point.ledger["cumulative"])


def read(path,pins):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest().upper()==pins[str(path)],"取证文件在读回过程中发生变化")
    return raw


class ContinuedDataset(Dataset):
    """Join the old prefix and a separately authorized recovered suffix."""

    def __init__(self,candidate,evidence,digest):
        from . import continuation

        self.release = continuation.verify(candidate)
        (self.candidate,self.evidence,self.identity,self.release_sha,
         self.pins,self.receipt,self.work) = authenticated_run(candidate,evidence,digest)
        self.original,state,_ = continuation.bound_source(self.release)
        self.model = self.original.model
        self.key = self.release["case_id"]
        self.model_input_sha256 = self.release["model"]["payload_sha256"]
        self.count = self.receipt["committed_global_step"]
        require(state.step<self.count<=self.release["window"]["last"] and
                self.receipt["committed_steps"]==self.count-state.step,"恢复正式 POST 前缀无效")
        self.points = list(self.original.points[:state.step])
        self._append(state.step+1,self.count,self.work,self.pins,self.release_sha,
                     self.release["resume"]["checkpoint_commit_sha256"],self.release["checkpoint_steps"])
        self._metadata()
        self.metadata["original_index_sha256"] = self.original.identity
        self.metadata["recovered_from_step"] = state.step

    def structure_pins(self):
        return super().structure_pins() | self.original.structure_pins()


def spatial_gradient(temperature, coordinates, connectivity, active):
    basis = 1+GAUSS8[:,None,:]*HEX8
    natural = np.stack([HEX8[:,i]*np.delete(basis,i,axis=-1).prod(axis=-1)/8 for i in range(3)],axis=-1)
    data = np.full((len(active),8,3),np.nan)
    cells = connectivity[active]
    positions = coordinates[cells]
    jac = np.einsum("eid,qik->eqdk",positions-positions[:,:1,:],natural)
    require(np.all(np.linalg.det(jac)>0),"热梯度使用的活动网格不合规")
    grad = np.einsum("qij,eqjd->eqid",natural,np.linalg.inv(jac))
    thermal = temperature[cells]
    data[active] = np.einsum("eqid,ei->eqd",grad,thermal-thermal[:,:1])
    return data
