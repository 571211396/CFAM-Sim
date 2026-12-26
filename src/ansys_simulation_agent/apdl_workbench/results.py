"""Read sealed scientific outputs and export values with their original identity."""

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from ansys_simulation_agent.apdl_platform.paths import PROJECT, project_path
from ansys_simulation_agent.apdl_platform_phase3.history import SurfaceArchive, require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase3.replay import GAUSS8, HEX8, shape_weights

from . import project


BPR = PROJECT/"results/apdl_platform_phase3/20261202/THERMAL_HISTORY_SEAL.json"
BPR_SHA = "RETIRED_NOT_A_PUBLIC_INPUT"
PHASE6 = PROJECT/"results/apdl_platform_phase6/20261203"
THERMAL = PHASE6/"native_thermal_r2"
STRUCTURAL = PHASE6/"native_structural_r2"
THERMAL_SPEC = ("NATIVE_THERMAL_R2_ARCHIVE.json","RETIRED_NOT_A_PUBLIC_INPUT",
                "NATIVE_PROCESS_FIELDS.npz","RETIRED_NOT_A_PUBLIC_INPUT")
STRUCTURAL_SPEC = ("NATIVE_STRUCTURAL_R2_ARCHIVE.json","RETIRED_NOT_A_PUBLIC_INPUT",
                   "NATIVE_STRUCTURAL_FIELDS.npz","RETIRED_NOT_A_PUBLIC_INPUT")
PROCESS_INPUT = PHASE6/"full_process_preparation/PROCESS_INPUT.json"
PROCESS_SHA = "RETIRED_NOT_A_PUBLIC_INPUT"
COMPONENTS = ("XX","YY","ZZ","XY","YZ","XZ")


@dataclass(frozen=True)
class Field:
    data: np.ndarray
    location: str
    unit: str
    label: str
    coordinates: str = "global"
    origin: str = "archived_or_native_POST"


@dataclass
class Frame:
    dataset: str
    index: int
    event: str
    time: str
    source: str
    source_sha256: str
    xyz_m: np.ndarray
    cells: np.ndarray
    node_ids: np.ndarray
    element_ids: np.ndarray
    materials: np.ndarray
    axes: np.ndarray
    active: np.ndarray
    fields: dict[str,Field]
    displacement: np.ndarray | None
    metadata: dict

    def selection(self, material=None):
        live = self.active & (self.materials == material) if material is not None else self.active.copy()
        nodal = np.zeros(len(self.xyz_m),bool)
        nodal[self.cells[live]] = True
        return nodal,live

    def samples(self, name, material=None):
        field = self.fields[name]
        node,cell = self.selection(material)
        if field.location == "node":
            return self.xyz_m[node],field.data[node],self.node_ids[node],np.zeros(node.sum(),dtype=int)
        if field.location == "element":
            return self.xyz_m[self.cells[cell]].mean(axis=1),field.data[cell],self.element_ids[cell],np.zeros(cell.sum(),dtype=int)
        corners = self.xyz_m[self.cells[cell]]
        xyz = np.einsum("qi,eid->eqd",shape_weights(GAUSS8),corners)
        return xyz.reshape(-1,3),field.data[cell].ravel(),np.repeat(self.element_ids[cell],8),np.tile(np.arange(1,9),cell.sum())


def read_pin(item):
    p = Path(item["path"])
    verified_sha(p,item["sha256"])
    return p


def summary_csv(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


class BprDataset:
    def __init__(self, case):
        verified_sha(BPR,BPR_SHA)
        seal = project.load_json(BPR)
        require(sum(c["steps"] for c in seal["cases"].values()) == seal["total_unique_workflow_steps"] == 7504,
                "Unexpected BPR sealed study length")
        self.record = seal["cases"][case]
        self.key, self.count = case,self.record["steps"]
        self.reader = SurfaceArchive(self.record)
        self.mesh = self.reader.mesh
        self.series = summary_csv(read_pin(self.record["series"]))
        require(len(self.series) == self.count, "BPR summary rows do not match the sealed clock")
        archive = self.reader.path
        require(archive.stat().st_size == self.record["archive_bytes"], "Sealed BPR ZIP size changed")
        self.archive = ZipFile(archive)
        index = self.archive.read("SHA256_INDEX.json")
        require(sha256(index).hexdigest().upper() == self.record["index_sha256"], "BPR member index changed")
        self.index = json.loads(index)
        names = self.archive.namelist()
        require(len(names) == len(set(names)) == self.record["archive_members"]+1
                and set(names)-{"SHA256_INDEX.json"} == set(self.index), "BPR member set differs from its seal")
        self.metadata = {"case":case,"frames":self.count, "source":"ANSYS_NATIVE_THERMAL_ARCHIVE", "scientific_role":self.record["role"],
                         "original_science_qualification":self.record["original_science_qualification"],
                         "experiment":self.record["experimental_designation"], "archive_sha256":self.record["archive"]["sha256"],
                         "material_card":self.record["thermal_material"], "case_configuration":self.record["case"],
                         "ROI_median_C":self.record["ROI_median_C"], "maximum_C":self.record["maximum_C"],
                         "engineering":[r["receipt"]["status"] for r in self.record["native_chain"]]}

    def close(self):
        self.archive.close()

    def frame(self, index):
        require(0 <= index < self.count,"Frame outside the archived thermal clock")
        frame, ledger = self.reader._decode(self.archive,self.index,index+1)
        mesh = self.mesh
        name = f"{self.record['field_prefix']}/field{self.reader.model.tag(index+1)}.npz"
        return Frame(self.key,index,f"STEP_{index+1}",str(frame.right_s),"ANSYS_NATIVE_THERMAL",self.index[name],
                     mesh.node_xyz_m,mesh.connectivity,mesh.node_ids,mesh.element_ids,mesh.material_ids,mesh.axes,frame.active,
                     {"temperature":Field(frame.temperature_K,"node","K","温度"),
                      "birth":Field(mesh.first_active_step,"element","1","首次活动步")},None,ledger | dict(self.series[index]))


def tensors(values):
    x,y,z,xy,yz,xz = np.moveaxis(values,-1,0)
    return np.stack((x,xy,xz,xy,y,yz,xz,yz,z),axis=-1).reshape(*x.shape,3,3)


def heat_flux(temperature, xyz, conn, active, axes, material_ids, conductivity):
    """Derived Fourier flux at the actual temperature mesh Gauss8 positions."""
    shape = 1+GAUSS8[:,None,:]*HEX8[None,:,:]
    natural = np.stack([HEX8[:,i]*np.delete(shape,i,axis=-1).prod(axis=-1)/8 for i in range(3)],axis=-1)
    coords = xyz[conn[active]]
    jacobian = np.einsum("eid,qik->eqdk",coords,natural)
    require((np.linalg.det(jacobian)>0).all(),"Invalid active surface-aligned HEX8 Jacobian in flux mapping")
    grads = np.einsum("qij,eqjd->eqid",natural,np.linalg.inv(jacobian))
    raw = temperature[conn[active]]
    gradient = np.einsum("eijx,ej->eix",grads,raw-raw[:,0,None])
    local = np.array([np.diag(conductivity[int(mid)]) for mid in material_ids[active]])
    matrix = axes[active]@local@axes[active].transpose(0,2,1)
    q = np.full((len(conn),8,3),np.nan)
    q[active] = -np.einsum("eij,eqj->eqi",matrix,gradient)
    return {f"q{a}":Field(q[:,:,i],"gauss8","W/m²",f"导热通量 q{a}",origin="FOURIER_DERIVED_FROM_NODE_TEMP")
            for i,a in enumerate("xyz")}


class Phase6Dataset:
    def __init__(self, kind):
        self.key = kind
        self.structural = kind == "phase6_structure"
        directory,spec = (STRUCTURAL,STRUCTURAL_SPEC) if self.structural else (THERMAL,THERMAL_SPEC)
        meta,meta_sha,fields,fields_sha = spec
        self.path = directory/fields
        self.pin = verified_sha(self.path,fields_sha)
        verified_sha(directory/meta,meta_sha)
        self.archive = project.load_json(directory/meta)
        record_name = "STRUCTURAL_HISTORIES.csv" if self.structural else "NATIVE_THERMAL_LEDGER.csv"
        verified_sha(directory/record_name,self.archive["CSV_SHA256" if self.structural else "derived_ledger_sha256"])
        self.series = summary_csv(directory/record_name)
        with np.load(self.path,allow_pickle=False) as arrays:
            self.data = {k:arrays[k] for k in arrays.files}
        self.xyz = self.data["coordinates_m"]
        self.cells = self.data["connectivity_1_based"]-1 if self.structural else self.data["connectivity"]
        self.count = len(self.data["exact_time_s"])
        require(self.count == len(self.series) == (92 if self.structural else 91), "Incomplete original process sequence")
        self.metadata = {"case":kind,"frames":self.count,"science":self.archive.get("native_science"),
                         "engineering":self.archive.get("native_receipt_status",self.archive.get("native_receipt_original")),
                         "source":"ANSYS_NATIVE_STRUCTURAL_DPF" if self.structural else "ANSYS_NATIVE_THERMAL_AND_COMMITTED_CHEMISTRY",
                         "archive_sha256":meta_sha,"fields_sha256":fields_sha}
        if not self.structural:
            self.conductivity={int(k):v["conductivity_W_mK"] for k,v in phase6_process()["synthetic_materials"].items()}

    def frame(self,index):
        require(0 <= index < self.count,"Frame outside the archived process history")
        d,meta = self.data,dict(self.series[index])
        fields = {}
        deformation = None
        time = str(d["exact_time_s"][index])
        if self.structural:
            live = d["mechanically_active"][index]
            event = str(d["event_id"][index])
            require(event == meta["event_id"] and time == meta["physical_time_s"], "Structural time/event binding changed")
            deformation = d["displacement_m"][index]
            fields["U"] = Field(np.linalg.norm(deformation,axis=1),"node","m","位移模")
            fields["reaction"] = Field(np.linalg.norm(d["reaction_N"][index],axis=1),"node","N","约束反力模")
            fields["warpage"] = Field(d["top_detrended_z_m"][index],"node","m","顶面去平面翘曲")
            stress = d["stress_global_Pa"][index]
            mat = tensors(stress[live])
            principal = np.full((len(live),3),np.nan)
            principal[live] = np.linalg.eigvalsh(mat)
            fields["S1"] = Field(principal[:,2],"element","Pa","最大主应力")
            fields["S3"] = Field(principal[:,0],"element","Pa","最小主应力")
            local = np.einsum("eij,eik,ekl->ejl",d["material_axes"][live],mat,d["material_axes"][live])
            for j, label in enumerate(("fibre","transverse","through")):
                component = np.full(len(live),np.nan)
                component[live] = local[:,j,j]
                fields[label] = Field(component,"element","Pa",("沿纤维轴应力","局部横向应力","局部厚向应力")[j],"material")
            for j,axis in enumerate("xyz"):
                fields[f"U{axis}"] = Field(deformation[:,j],"node","m",f"{axis.upper()} 位移")
                fields[f"R{axis}"] = Field(d["reaction_N"][index,:,j],"node","N",f"{axis.upper()} 反力")
            for j,axis in enumerate(COMPONENTS):
                fields[f"S{axis}"] = Field(stress[:,j],"element","Pa",f"全局 S{axis}")
                for kind,label in (("elastic","弹性"),("thermal","热"),("chemical","化学固化"),("total_strain_since_gel","凝胶后总")):
                    key = kind if kind == "total_strain_since_gel" else f"{kind}_strain"
                    fields[f"{kind}_{axis}"] = Field(d[f"{key}_global"][index,:,j],"element","1",f"{label}应变 {axis}")
            source = "ANSYS_DPF_ELEMENT_MEANS_AND_DERIVED_LOCAL_STRESS"
        else:
            live = d["active"][index]
            event = f"STEP_{index+1}"
            fields = {"temperature":Field(d["temperature_K"][index],"node","K","温度"),
                      "alpha":Field(d["alpha"][index],"gauss8","1","固化度"),
                      "alpha_rate":Field(d["alpha_rate_s_inv"][index],"gauss8","s^-1","固化速率"),
                      "hgen":Field(d["HGEN_W_m3"][index],"element","W/m³","实际 HGEN"),
                      "reaction_energy":Field(d["reaction_energy_J_by_point"][index],"gauss8","J","积分点反应热"),
                      "birth":Field(d["first_active_step"],"element","1","首次活动步")}
            fields.update(heat_flux(d["temperature_K"][index],self.xyz,self.cells,live,d["material_axes"],d["material_id"],self.conductivity))
            source = "ANSYS_NATIVE_TEMP_HGEN_AND_COMMITTED_GAUSS8_KINETICS"
        node = d.get("node_id",np.arange(1,len(self.xyz)+1))
        element = d.get("element_id",np.arange(1,len(self.cells)+1))
        meta["upstream_commit_sha256"] = str(d["thermal_joint_sha256" if self.structural else "native_commit_sha256"][index])
        return Frame(self.key,index,event,time,source,self.pin,self.xyz,self.cells,node,element,d["material_id"],
                     d["material_axes"],live,fields,deformation,meta)


def phase6_process():
    verified_sha(PROCESS_INPUT,PROCESS_SHA)
    return project.load_json(PROCESS_INPUT)


def fibre_audit():
    history = Phase6Dataset("phase6_structure")
    d = history.data
    require(tuple(d["component_order"]) == COMPONENTS, "Unknown archived stress tensor ordering")
    results = []
    relative = 0.
    different = 0
    for index,archived in enumerate(history.archive["steps"]):
        live = d["mechanically_active"][index]
        direction = d["material_axes"][live,:,0]
        raw = d["stress_global_Pa"][index,live]
        stress = tensors(raw)
        fibre = (direction[:,None,:] @ stress @ direction[:,:,None])[:,0,0]
        global_x = raw[:,0]
        original = d["fibre_stress_Pa"][index,live]
        np.testing.assert_allclose(fibre,original,rtol=2e-14,atol=1e-8)
        p,q = float(np.abs(global_x).max()),float(np.abs(fibre).max())
        np.testing.assert_allclose([p,q],[archived["peak_abs_Sxx_Pa"],archived["peak_abs_fibre_stress_Pa"]],rtol=2e-14,atol=1e-8)
        matched = np.isclose(abs(global_x),p,rtol=1e-12,atol=1e-8) & np.isclose(abs(fibre),q,rtol=1e-12,atol=1e-8)
        common_x = matched & np.isclose(abs(direction[:,0]),1,rtol=0,atol=1e-12)
        relative = max(relative,float(np.abs(fibre-original).max()))
        different += int(np.count_nonzero(np.abs(fibre-global_x) > 1e-6))
        results.append({"event_id":archived["event_id"],"time_s":archived["physical_time_s"],
                        "global_abs_peak_Pa":p,"fibre_abs_peak_Pa":q,"peak_difference_Pa":q-p,
                        "common_X_fibre_peak_elements":d["element_id"][live][common_x].tolist(),
                        "largest_local_difference_Pa":float(np.abs(fibre-global_x).max())})
    return {"definition":"global Sxx = eX.T @ S @ eX, local fibre stress = a1.T @ S @ a1",
            "native_fields_sha256":history.pin,"events":results,"compared_events":len(results),
            "events_with_shared_X_fibre_peak":sum(bool(r["common_X_fibre_peak_elements"]) for r in results),
            "local_values_different_above_1uPa":different,"max_fibre_array_roundtrip_abs_Pa":relative,
            "largest_local_global_difference_Pa":max(r["largest_local_difference_Pa"] for r in results)}


def open_dataset(key):
    if key in {"phase6_thermal", "phase6_structure"}:
        return Phase6Dataset(key)
    if key in {"bpr100", "bpr150", "bpr150_fine", "bpr200"}:
        return BprDataset(key)
    raise ValueError(f"Unknown sealed demonstration dataset {key}")


class NativeDataset:
    """Only indexed formal POST data from this workspace's single-start release."""

    def __init__(self, candidate, evidence, index_sha256):
        from . import native
        from ansys_simulation_agent import storage
        from ansys_simulation_agent.apdl_platform_smp import runner as smp

        root = project_path(candidate)
        self.evidence = project_path(evidence)
        require(self.evidence.parent == smp.RUNS,"Choose a native run from the existing SMP run registry")
        index = self.evidence/"NATIVE_EVIDENCE_SHA256_INDEX.json"
        self.identity = verified_sha(index,index_sha256.upper())
        self.pins = project.load_json(index)["files"]
        release = native.verify(root)
        self.model,_ = native.load_model(root,release)
        self.key = release["case_id"]
        receipt = json.loads(self.read(self.evidence/"BATCH_NATIVE_RECEIPT.json"))
        self.work = Path(receipt["work"]).resolve(strict=True)
        require(self.work.parent == storage.storage_paths().mapdl_run_root.resolve(),"Wrong guarded work directory")
        self.count = receipt["committed_steps"]
        require(type(self.count) is int and 1 <= self.count <= self.model.steps and receipt["data_integrity"],
                "This run has no verified formal POST history")
        claim = receipt["claim"]
        src = Path(claim["path"])
        require(src.parent == smp.CLAIMS,"Wrong native-start claim registry")
        verified_sha(src,claim["sha256"])
        binding = project.load_json(src)
        self.release_sha = sha_file(root/"OFFLINE_RELEASE.json")
        require(binding == claim["binding"] and binding["release_sha256"] == self.release_sha
                and binding["entry_sha256"] == sha_file(root/"batch_entry.py") and binding["work"] == str(self.work)
                and binding["evidence_root"] == str(self.evidence),"The release does not own this native result")
        self.series = []
        self.chain = []
        parent = None
        for step in range(1,self.count+1):
            filename = self.work/f"joint_commit{step:03d}.json"
            doc = json.loads(self.read(filename))
            expected = self.model.interval(step)
            require(doc["status"] == "POST_ACK_COMMITTED" and doc["physical_step"] == step
                    and doc["parent_commit_sha256"] == parent and doc["creator_release_sha256"] == self.release_sha
                    and Fraction(doc["physical_time_s"]) == expected.right_s,
                    "The formal POST chain is incomplete or from a different model")
            ack = self.read(self.work/f"gpost{step:03d}.ok")
            require(ack.strip() == b"BALLOW=1", "Missing formal POST release")
            for old,expected_pin in doc["native_checkpoint"].items():
                require(self.pins[str(self.work/old)] == expected_pin["sha256"], "Checkpoint identity differs from the index")
            self.chain.append(doc)
            parent = self.pins[str(filename)]
            self.series.append(json.loads(self.read(self.work/f"dual{step:03d}.json")))
        self.metadata = {"frames":self.count,"expected_frames":self.model.steps,"native_solves":receipt["SOLVE_calls"],
                         "science":receipt["scientific_status"],"native_completion":receipt["native_completion"],
                         "engineering":receipt["status"],"source_receipt":str(self.evidence/"BATCH_NATIVE_RECEIPT.json"),
                         "evidence_index_sha256":self.identity,"release_sha256":self.release_sha,
                         "structure_input_ready":bool(self.count==self.model.steps and receipt["native_completion"]=="WINDOW_COMPLETE"
                            and receipt["scientific_status"]=="FULL_PROCESS_JOINT_SCIENCE_VERIFIED" and receipt.get("safe_drain")
                            and receipt.get("monitor_closed") and not receipt.get("resource_fault") and not receipt.get("failures"))}

    def read(self,path):
        raw = Path(path).read_bytes()
        require(sha256(raw).hexdigest().upper() == self.pins[str(path)], f"Native evidence changed: {path}")
        return raw

    def frame(self,index):
        require(0 <= index < self.count,"The requested increment has no formal POST")
        step = index+1
        path = self.work/f"field{step:03d}.npz"
        meta = self.series[index]
        require(meta["field_sha256"] == self.pins[str(path)],"Temperature field versus accepted ledger mismatch")
        with np.load(BytesIO(self.read(path)),allow_pickle=False) as raw:
            temp,live = raw["temperature_K"],raw["active"]
            time = str(raw["physical_time_s"])
        chemicals = self.work/f"joint{step:03d}.npz"
        require(self.chain[index]["joint_state"]["sha256"] == self.pins[str(chemicals)],"Joint material state identity changed")
        with np.load(BytesIO(self.read(chemicals)),allow_pickle=False) as raw:
            require(np.array_equal(raw["temperature_K"],temp) and np.array_equal(raw["active"],live),
                    "Temperature or active material differs across joint state outputs")
            alpha,rate,hgen = raw["alpha"],raw["alpha_rate_s_inv"],raw["mapped_hgen_W_m3"]
        mesh = self.model.definition
        require(np.array_equal(live, self.model.interval(step).active), "The native active set does not bind the route")
        fields = {"temperature":Field(temp,"node","K","温度"),"birth":Field(mesh.first_active_step,"element","1","首次活动步")}
        fields.update(heat_flux(temp,mesh.node_xyz_m,mesh.connectivity,live,mesh.axes,mesh.material_ids,
                                {mid:c.conductivity_W_mK for mid,c in self.model.thermal.items()}))
        if self.model.doc["mode"] in project.CURE_MODES:
            fields.update(alpha=Field(alpha,"gauss8","1","固化度"),alpha_rate=Field(rate,"gauss8","s^-1","固化速率"),
                          hgen=Field(hgen,"element","W/m³","实际 HGEN"))
        return Frame(self.key,index,f"STEP_{step}",time,"ANSYS_NATIVE_COMMITTED_POST",self.pins[str(path)],
                     mesh.node_xyz_m,mesh.connectivity,mesh.node_ids,mesh.element_ids,mesh.material_ids,mesh.axes,
                     live,fields,None,meta)

    def increments(self):
        from ansys_simulation_agent.apdl_platform_phase5.history import Increment
        require(self.metadata["structure_input_ready"],"Structure needs complete, scientifically verified, safely released native thermal POSTs")
        for index in range(self.count):
            step=index+1
            frame=self.frame(index)
            tag=f"{step:03d}"
            row=self.model.interval(step)
            with np.load(BytesIO(self.read(self.work/f"field{tag}.npz")),allow_pickle=False) as field, \
                 np.load(BytesIO(self.read(self.work/f"joint{tag}.npz")),allow_pickle=False) as chemical:
                yield Increment(step,row.left_s,row.right_s,field["seed_K"],field["temperature_K"],frame.active,
                                chemical["born_step"],chemical["alpha_left"],chemical["alpha"],chemical["alpha_at_birth"],
                                chemical["alpha_rate_s_inv"],self.identity,self.pins[str(self.work/f"joint_commit{tag}.json")],
                                self.series[index]["cumulative"])


def extrema(frame,name,material=None):
    xyz,data,ids,point = frame.samples(name,material)
    valid = np.isfinite(data)
    require(valid.any(),"The selected field has no active finite values")
    usable = np.flatnonzero(valid)
    def item(i):
        return {"value":float(data[i]),"xyz_m":xyz[i].tolist(),"id":int(ids[i]),"gauss_index":int(point[i]) or None}
    return {"min":item(usable[data[valid].argmin()]),"max":item(usable[data[valid].argmax()]),"unit":frame.fields[name].unit}


def probe(frame,name,xyz_m,material=None):
    xyz,data,ids,point = frame.samples(name,material)
    valid = np.flatnonzero(np.isfinite(data))
    require(len(valid)>0,"The selected field has no active finite values")
    dist = np.linalg.norm(xyz[valid]-np.asarray(xyz_m),axis=1)
    j = int(dist.argmin())
    i = valid[j]
    return {"event":frame.event,"time_s":frame.time,"value":float(data[i]),"unit":frame.fields[name].unit,
            "xyz_m":xyz[i].tolist(),"distance_m":float(dist[j]),"id":int(ids[i]),"gauss_index":int(point[i]) or None,
            "location":frame.fields[name].location,"source":frame.source,"sha256":frame.source_sha256,
            "field_origin":frame.fields[name].origin}


def export_field(frame,name,path,material=None):
    target = project.output_directory(path)
    target.parent.mkdir(parents=True,exist_ok=True)
    field = frame.fields[name]
    xyz,data,ids,gp = frame.samples(name,material)
    valid = np.flatnonzero(np.isfinite(data))
    if field.location == "node":
        labels = np.full(len(ids), material if material is not None else "shared",dtype=object)
    else:
        association = dict(zip(frame.element_ids,frame.materials,strict=True))
        labels = [int(association[i]) for i in ids]
    with target.open("x",encoding="utf-8-sig",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("dataset","event","time_exact_s","time_s","entity_id","gauss_index","x_m","y_m","z_m",
                         "value","unit","material_id","location","coordinate_system","data_source","source_sha256","field_origin"))
        writer.writerows((frame.dataset,frame.event,frame.time,float(Fraction(frame.time)),int(ids[i]),int(gp[i]) or "",
                          *xyz[i],data[i],field.unit,labels[i],field.location,field.coordinates,frame.source,
                          frame.source_sha256,field.origin) for i in valid)
    return target


def export_bundle(frame,directory,*,name=None,material=None):
    target = project.output_directory(directory)
    target.mkdir(parents=True,exist_ok=False)
    nodal,live = frame.selection(material)
    fields = {k:f for k,f in frame.fields.items() if name is None or name == k}
    manifest = {"dataset":frame.dataset,"event":frame.event,"time_exact_s":frame.time,"source":frame.source,
                "source_sha256":frame.source_sha256,"active_region_material_filter":material,"field_schema":{
                    k:{"unit":v.unit,"location":v.location,"label":v.label,"coordinate_system":v.coordinates,
                       "field_origin":v.origin} for k,v in fields.items()},
                "derived_view_fields":"Source field positions retained; Gauss8 values remain separate in NPZ and CSV",
                "frame_evidence":frame.metadata}
    arrays = {"xyz_m":frame.xyz_m,"connectivity_zero_based":frame.cells,"node_id":frame.node_ids,
              "element_id":frame.element_ids,"material_id":frame.materials,"material_axes":frame.axes,
              "active":frame.active,"selected_elements":live,"selected_nodes":nodal}
    if frame.displacement is not None:
        arrays["displacement_m"] = frame.displacement
    with (target/"FIELD_DATA.npz").open("xb") as stream:
        np.savez_compressed(stream,**arrays,**{k:v.data for k,v in fields.items()})
    manifest["field_file_sha256"] = sha_file(target/"FIELD_DATA.npz")
    project.write_exclusive(target/"FIELD_PROVENANCE.json",manifest)
    if name is not None:
        export_field(frame,name,target/"FIELD_VALUES.csv",material)
    return target


def export_vtu(frame,name,path,material=None):
    import pyvista as pv
    target = project.output_directory(path)
    target.parent.mkdir(parents=True,exist_ok=True)
    require(target.suffix.lower()==".vtu" and not target.exists(),"Use a new VTU file path")
    nodal,cell = frame.selection(material)
    conn,nodes = frame.cells[cell],np.flatnonzero(nodal)
    require(len(conn)>0,"No selected active cells to export")
    lookup = np.full(len(nodal),-1,dtype=int)
    lookup[nodes] = np.arange(len(nodes))
    vtk_conn = np.c_[np.full(len(conn),8,dtype=int),lookup[conn]].ravel()
    mesh = pv.UnstructuredGrid(vtk_conn,np.full(len(conn),pv.CellType.HEXAHEDRON,dtype=np.uint8),frame.xyz_m[nodes])
    mesh.point_data["node_id"] = frame.node_ids[nodes]
    mesh.cell_data["element_id"] = frame.element_ids[cell]
    mesh.cell_data["material_id"] = frame.materials[cell]
    mesh.cell_data["material_axes_global_columns"] = frame.axes[cell].reshape(-1,9)
    meta = frame.fields[name]
    if meta.location == "node":
        mesh.point_data[name] = meta.data[nodes]
    else:
        mesh.cell_data[name] = meta.data[cell]
    if frame.displacement is not None:
        mesh.point_data["displacement_m"] = frame.displacement[nodes]
    for key,value in {"event":frame.event,"physical_time_exact_s":frame.time,"source":frame.source,
                      "unit":meta.unit,"field_location":meta.location,"coordinate_system":meta.coordinates,
                      "source_sha256":frame.source_sha256,"field_origin":meta.origin}.items():
        mesh.field_data[key] = [value]
    mesh.save(target)
    return target


def write_probe_history(dataset,name,indices,xyz_m,output,material=None):
    target = project.output_directory(output)
    target.parent.mkdir(parents=True,exist_ok=True)
    columns = ("event","time_s","value","unit","xyz_m","distance_m","id","gauss_index","location","source","sha256","field_origin")
    with target.open("x",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        for index in indices:
            frame=dataset.frame(index)
            try:
                item=probe(frame,name,xyz_m,material)
            except ValueError:
                item={"event":frame.event,"time_s":frame.time,"location":frame.fields[name].location,
                      "source":frame.source,"sha256":frame.source_sha256}
            writer.writerow(item)
    return target
