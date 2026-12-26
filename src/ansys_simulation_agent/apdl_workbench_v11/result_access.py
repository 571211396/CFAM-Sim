"""Read authenticated result sources through a bounded frame cache."""

from collections import OrderedDict
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_platform_smp.surface_run import vector
from ansys_simulation_agent.apdl_workbench import project, results

from . import structure


class NativeThermal(results.NativeDataset):
    def __init__(self, candidate, evidence, index_sha256):
        self.candidate = Path(candidate).resolve(strict=True)
        super().__init__(self.candidate, evidence, index_sha256)
        self.model_input_sha256 = project.load_json(self.candidate / "OFFLINE_RELEASE.json")["model"]["payload_sha256"]

    def read_applied_hgen(self, step):
        path = self.work / f"nhgen{step:03d}.txt"
        metadata = self.series[step-1]
        require(self.pins[str(path)] == metadata["pre_native_inputs"]["nhgen"]["sha256"],
                "Native HGEN source differs from the POST ledger")
        return vector(self.read(path), len(self.model.conn))

    def frame(self, index):
        frame = super().frame(index)
        if "hgen" in frame.fields:
            native_sha = frame.metadata["pre_native_inputs"]["nhgen"]["sha256"]
            chemical_sha = frame.metadata["joint_state_sha256"]
            value = self.read_applied_hgen(index+1)
            require(np.all(value[~frame.active] == 0.0), "Inactive element has native HGEN")
            field = replace(frame.fields["hgen"], data=value, origin="ANSYS_NATIVE_PRE_HGEN_READBACK")
            chemical_fields = {k:replace(frame.fields[k],origin="COMMITTED_GAUSS8_CURE_INTEGRATION") for k in ("alpha","alpha_rate")}
            frame = replace(frame, fields=frame.fields | chemical_fields | {"hgen": field},
                            metadata=frame.metadata | {"field_sources_sha256": {"hgen": native_sha,
                                                                                "alpha": chemical_sha, "alpha_rate": chemical_sha}})
        return frame


def field_provenance(frame, field):
    source_sha = frame.metadata.get("field_sources_sha256", {}).get(field)
    return replace(frame, source_sha256=source_sha) if source_sha else frame


def fixed_sample(frame, name, anchor, material=None):
    frame = field_provenance(frame,name)
    xyz,values,ids,points = frame.samples(name,material)
    index = np.flatnonzero((ids == anchor["id"]) & (points == (anchor["gauss_index"] or 0)))
    require(len(index) <= 1, "Ambiguous fixed sampling identity")
    row = {"event":frame.event,"time_s":frame.time,"id":anchor["id"],"gauss_index":anchor["gauss_index"],
           "location":frame.fields[name].location,"unit":frame.fields[name].unit,"source_sha256":frame.source_sha256,
           "field_origin":frame.fields[name].origin,"source":frame.source,"value":None,"sample_status":"INACTIVE"}
    if len(index) and np.isfinite(values[index[0]]):
        i = index[0]
        require(np.array_equal(xyz[i],anchor["xyz_m"]), "Fixed material point coordinate changed")
        row.update(value=float(values[i]),sample_status="ACTIVE")
    return row | {"xyz_m":anchor["xyz_m"],"material_filter":material}


def write_fixed_probe(dataset, name, steps, anchor, target, material=None):
    output = project.output_directory(target)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x",encoding="utf-8-sig",newline="") as stream:
        writer = None
        for step in steps:
            row = fixed_sample(dataset.frame(step),name,anchor,material)
            if writer is None:
                writer = csv.DictWriter(stream,fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
    return output


class Frames:
    def __init__(self, source, capacity=3):
        require(type(capacity) is int and capacity > 0, "Set a positive frame cache capacity")
        self.source = source
        self.capacity = capacity
        self.cache = OrderedDict()

    def __getattr__(self, name):
        return getattr(self.source, name)

    def frame(self, index):
        if index not in self.cache:
            self.cache[index] = self.source.frame(index)
            if len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
        self.cache.move_to_end(index)
        return self.cache[index]

    def close(self):
        self.cache.clear()
        if hasattr(self.source, "close"):
            self.source.close()


def open_native(candidate, evidence, index_sha256):
    from . import continuation
    path = Path(candidate).resolve(strict=True)
    release = project.load_json(path / "OFFLINE_RELEASE.json")
    if release["status"] == structure.STATUS:
        return Frames(structure.Dataset(path, evidence, index_sha256))
    if release["status"] == continuation.STATUS:
        return Frames(ResumeDataset(path, evidence, index_sha256))
    require(path.name.startswith("wb_"), "Select a Workbench thermal or structural release")
    return Frames(NativeThermal(path, evidence, index_sha256))


class ResumeDataset(NativeThermal):
    """Present one physical clock with visibly distinct source and continued frames."""

    def __init__(self, candidate, evidence, digest):
        import json
        from fractions import Fraction
        from ansys_simulation_agent import storage
        from ansys_simulation_agent.apdl_platform.paths import project_path
        from ansys_simulation_agent.apdl_platform_phase3.history import sha_file, verified_sha
        from ansys_simulation_agent.apdl_platform_smp import runner as smp
        from . import continuation

        self.candidate = project_path(candidate)
        release = continuation.verify(self.candidate)
        self.evidence = project_path(evidence)
        require(self.evidence.parent == smp.RUNS, "Use the SMP evidence registry")
        path = self.evidence / "NATIVE_EVIDENCE_SHA256_INDEX.json"
        self.identity = verified_sha(path,digest.upper())
        index = project.load_json(path)
        self.pins = index["files"]
        raw = json.loads(self.read(self.evidence / "BATCH_NATIVE_RECEIPT.json"))
        window = release["window"]
        self.first = window["first"]
        self.count = window["last"]
        physical = list(range(self.first,self.count+1))
        require(raw["status"] == index["status"] and raw["MAPDL_launches"] == 1 and raw["data_integrity"]
                and raw["native_completion"] == "WINDOW_COMPLETE" and raw["scientific_status"] == continuation.SCIENCE
                and raw["SOLVE_calls"] == raw["committed_steps"] == len(physical)
                and raw["progress"]["committed_POST_steps"] == physical, "No complete continuation with formal same-thread checks")
        self.release_sha = sha_file(self.candidate/"OFFLINE_RELEASE.json")
        claim = raw["claim"]
        claim_file = Path(claim["path"])
        require(claim_file.parent==smp.CLAIMS,"Wrong native continuation claim registry")
        verified_sha(claim_file,claim["sha256"])
        record = project.load_json(claim_file)
        self.work = Path(raw["work"]).resolve(strict=True)
        require(self.work.parent == storage.storage_paths().mapdl_run_root.resolve()
                and record == claim["binding"] and record["release_sha256"] == self.release_sha
                and record["work"] == str(self.work) and record["evidence_root"] == str(self.evidence),
                "The verification run does not bind the signed continuation")
        self.original, _, _ = continuation.load_source(release["resume"])
        self.model = self.original.model
        self.model_input_sha256 = self.original.model_input_sha256
        self.key = release["case_id"]
        self.chain = list(self.original.chain[:self.first-1])
        self.series = list(self.original.series[:self.first-1])
        parent = release["resume"]["checkpoint_commit_sha256"]
        for step in physical:
            tag = f"{step:03d}"
            p = self.work/f"joint_commit{tag}.json"
            item = json.loads(self.read(p))
            overlap = json.loads(self.read(self.work/f"overlap{tag}.json"))
            require(item["status"] == "POST_ACK_COMMITTED" and item["creator_release_sha256"] == self.release_sha
                    and item["parent_commit_sha256"] == parent and item["physical_step"] == step
                    and Fraction(item["physical_time_s"]) == self.model.interval(step).right_s
                    and self.read(self.work/f"gpost{tag}.ok").strip() == b"BALLOW=1"
                    and overlap["limits"] == release["overlap_limits"]
                    and all(value <= overlap["limits"][key] for key,value in overlap["errors"].items()),
                    "Recovery time, accepted lineage or native comparison is incomplete")
            self.chain.append(item)
            self.series.append(json.loads(self.read(self.work/f"dual{tag}.json")) | {"source_window": "CONTINUATION"})
            parent = self.pins[str(p)]
        self.metadata = {"frames":self.count,"global_project_steps":window["global_steps"],"native_continuation_SOLVE":len(physical),
                         "original_prefix_steps":self.first-1,"release_sha256":self.release_sha,"evidence_index_sha256":self.identity,
                         "origin_evidence_index_sha256":self.original.identity,"structure_input_ready":False,
                         "science":continuation.SCIENCE,"native_completion":raw["native_completion"],"engineering":raw["status"]}

    def frame(self,index):
        if index < self.first-1:
            return self.original.frame(index)
        return super().frame(index)
