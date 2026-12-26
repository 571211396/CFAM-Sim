"""Resolve postprocessing inputs from the already authenticated Workbench archives."""

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import re
from zipfile import ZipFile

from ansys_simulation_agent.apdl_platform_phase3.history import require, verified_sha
from ansys_simulation_agent.apdl_workbench import project, results
from ansys_simulation_agent.apdl_workbench_v11 import result_access, structure


@dataclass(frozen=True)
class File:
    path: Path
    sha256: str
    member: str | None = None

    @property
    def size(self):
        if self.member is None:
            return self.path.stat().st_size
        with ZipFile(self.path) as archive:
            return archive.getinfo(self.member).file_size


@dataclass(frozen=True)
class Pair:
    database: File
    result: File
    extension: str
    local_time: Fraction
    load_step: int = 1
    substep: int = 1
    result_set: int = 1


def pair_members(members, prefix, ext):
    grouped = {}
    for name, digest in members.items():
        basename = name.replace("\\","/").rsplit("/",1)[-1]
        match = re.fullmatch(prefix+r"(\d+)\.(db|"+ext+r")",basename,re.I)
        if match is None:
            continue
        step, suffix = int(match[1]),match[2].lower()
        group = grouped.setdefault(step,{})
        require(suffix not in group,f"Duplicate signed {suffix} file at frame {step}")
        group[suffix] = (name,digest)
    for step, files in grouped.items():
        require(files.keys() == {"db",ext},f"Incomplete signed DB/{ext.upper()} pair at frame {step}")
    return grouped


class Sequence:
    def __init__(self,dataset,*,candidate=None,evidence=None):
        if isinstance(dataset,result_access.Frames):
            dataset = dataset.source
        self.dataset = dataset
        self.candidate = candidate
        self.evidence = evidence
        self.rows, self.pairs = [], {}
        if isinstance(dataset,results.BprDataset):
            self.bpr()
        elif isinstance(dataset,structure.Dataset):
            self.workbench_structure()
        elif isinstance(dataset,results.Phase6Dataset):
            self.phase6()
        elif isinstance(dataset,result_access.ResumeDataset):
            upstream = Sequence(dataset.original)
            self.workbench_heat(dataset)
            for ordinal,pair in upstream.pairs.items():
                if ordinal < dataset.first:
                    self.pairs[ordinal] = pair
        elif isinstance(dataset,results.NativeDataset):
            self.workbench_heat(dataset)
        else:
            raise ValueError("This dataset does not expose committed APDL result provenance")
        require(len(self.rows) == dataset.count and self.pairs.keys() <= set(range(1,dataset.count+1)),
                "The native frame inventory and Workbench clock differ")

    def add(self,step,event,physical,pair=None,*,physical_step=None,role=""):
        self.rows.append({"frame":step,"event":event,"event_role":role,"physical_step":physical_step or step,
                          "physical_time_exact_s":str(Fraction(physical))})
        if pair:
            self.pairs[step] = pair

    def bpr(self):
        data = self.dataset
        archive = data.reader.path
        native = pair_members(data.index,"check","rth")
        require(len(native) == data.record["native_DB_RTH_pairs_reported"],"BPR native pair count differs from its seal")
        for step in range(1,data.count+1):
            assets = native.get(step)
            pair = None
            if assets:
                db, rth = [File(archive,digest,name) for name,digest in (assets["db"],assets["rth"])]
                pair = Pair(db,rth,"rth",data.reader.dt)
            self.add(step,f"STEP_{step}",step*data.reader.dt,pair)

    def phase6(self):
        data = self.dataset
        extension = "rst" if data.structural else "rth"
        inventory = pair_members(data.archive["archived_files"],"hist" if data.structural else "check",extension)
        for n,row in enumerate(data.series,1):
            files = inventory.get(n)
            pair = None
            if files:
                db, result = [File(data.path.parent/name,meta["sha256"]) for name,meta in (files["db"],files[extension])]
                if data.structural:
                    spec = data.archive["steps"][n-1]["native_result_set"]
                    pair = Pair(db,result,extension,Fraction(spec["local_static_clock"]),spec["load_step"],spec["substep"])
                else:
                    pair = Pair(db,result,extension,Fraction(row["native_local_dt_s"]))
            self.add(n,row.get("event_id",f"STEP_{n}"),row["physical_time_s"],pair,
                     physical_step=int(row.get("physical_step",n)),role=row.get("role",""))

    def workbench_heat(self,data):
        resumed = isinstance(data,result_access.ResumeDataset)
        for i,commit in enumerate(data.chain,1):
            pair = None
            files = commit["native_checkpoint"]
            if files and (not resumed or i >= data.first):
                paths = {}
                for name,entry in files.items():
                    p = data.work/name
                    suffix = Path(name).suffix
                    require(name == Path(name).name and suffix in {".db",".rth"} and suffix not in paths
                            and data.pins[str(p)] == entry["sha256"],"Thermal POST points to an unexpected native file")
                    paths[suffix] = File(p,entry["sha256"])
                frame = data.model.interval(i)
                pair = Pair(paths[".db"],paths[".rth"],"rth",frame.right_s-frame.left_s)
            self.add(i,f"STEP_{i}",commit["physical_time_s"],pair)

    def workbench_structure(self):
        data = self.dataset
        require(self.evidence is not None,"Choose the corresponding Workbench structural evidence directory")
        directory = Path(self.evidence).resolve(strict=True)
        index = directory/"NATIVE_EVIDENCE_SHA256_INDEX.json"
        verified_sha(index,data.pin)
        pins = project.load_json(index)["files"]
        receipt = directory/"BATCH_NATIVE_RECEIPT.json"
        verified_sha(receipt,pins[str(receipt)])
        binding = project.load_json(receipt)
        directory = Path(binding["work"])
        if self.candidate is not None:
            signed = Path(binding["claim"]["binding"]["work"])
            require(signed == directory,"Structural postprocessing workspace differs from its claim")
        for n,row in enumerate(data.series,1):
            db, rst = [File(directory/f"hist{n:03}.{ext}",pins[str(directory/f"hist{n:03}.{ext}")])
                       for ext in ("db","rst")]
            self.add(n,row["event_id"],row["physical_time_s"],Pair(db,rst,"rst",Fraction(1)),
                     physical_step=row["physical_step"],role=row["role"])

    def timeline(self):
        for row in self.rows:
            pair = self.pairs.get(row["frame"])
            yield row | {"representation":"NATIVE_PAIR" if pair else "COMMITTED_FIELD_RECONSTRUCTION",
                         "native_local_time_s":str(pair.local_time) if pair else "",
                         "native_load_step":pair.load_step if pair else "",
                         "native_substep":pair.substep if pair else "",
                         "native_result_set":pair.result_set if pair else ""}
