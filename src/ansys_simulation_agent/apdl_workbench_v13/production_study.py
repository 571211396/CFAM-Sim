"""Independent mesh/time verification at common physical positions and times."""

from dataclasses import asdict
from fractions import Fraction
import math
from pathlib import Path
import time

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file
from ansys_simulation_agent.apdl_platform_phase3.replay import HEX8
from ansys_simulation_agent.apdl_platform_phase4.engine import Ledger
from ansys_simulation_agent.apdl_workbench import project

from . import recipe, thermal_tracks
from .production_model import energy_step


LIMITS = {
    "space": {"temperature_abs_K": 1.5, "temperature_rel_rise": .05,
              "gradient_abs_K_m": 500., "gradient_rel": .16, "absorbed_energy_rel": .005},
    "time": {"temperature_abs_K": .65, "temperature_rel_rise": .03,
             "gradient_abs_K_m": 300., "gradient_rel": .10, "absorbed_energy_rel": .005},
}
ENERGY_ERROR_J = 5e-8


class Probes:
    def __init__(self, compiled, gauge_m):
        layout = compiled.layout
        require(len(layout.tracks)==1 and not layout.tracks[0].prebuilt,
                "这项工作台灵敏度核验选用独立基板和一条连续打印道")
        self.track = layout.tracks[0]
        m = self.mesh = compiled.model.definition
        self.axes = tuple(np.asarray(compiled.doc["geometry"]["axes_m"][k]) for k in "xyz")
        corner = m.node_xyz_m[m.connectivity]
        self.low,self.high = corner.min(axis=1),corner.max(axis=1)
        sides = self.high-self.low
        self.qualities = {"min_cell_size_m":sides.min(axis=0).tolist(),"max_cell_size_m":sides.max(axis=0).tolist(),
             "max_aspect_ratio":float(np.max(sides.max(axis=1)/sides.min(axis=1))),
             "min_rectangular_Jacobian_det_m3":float(m.volume_m3.min()/8),"scaled_Jacobian":1.}
        self.cells = np.full(tuple(len(a)-1 for a in self.axes),-1,dtype=np.int32)
        self.cells[tuple(np.searchsorted(a,self.low[:,i]) for i,a in enumerate(self.axes))] = np.arange(len(m.element_ids))
        self.base = float(layout.origin[2]+layout.size[2])
        self.gauge = gauge_m
        top = self.track.start[2]
        require(0<gauge_m/2<min(top-self.base,layout.size[2]),"界面温度梯度量距超出层厚")
        base_nodes = np.unique(m.connectivity[m.regions=="substrate"])
        printed = np.unique(m.connectivity[m.regions!="substrate"])
        shared = np.intersect1d(base_nodes,printed)
        print_interface = printed[np.abs(m.node_xyz_m[printed,2]-self.base)<1e-12]
        require(np.array_equal(shared,print_interface) and len(shared)>0,"基板与打印道没有完整的共节点界面")
        self.qualities["shared_interface_nodes"] = len(shared)
        self.qualities["material_axis_orthogonality_abs"] = float(np.max(np.abs(
            m.axes.transpose(0,2,1)@m.axes-np.eye(3))))
        self.travel = np.array(self.track.end[:2])-self.track.start[:2]
        self.length = float(np.linalg.norm(self.travel))
        self.direction = self.travel/self.length
        self.start = np.asarray(self.track.start[:2])
        self.end = self.start+self.travel
        self.top = top
        self.fixed = [self.sample((*(self.start+self.travel*p),height))
                      for p in (.1,.5,.9) for height in (self.base,self.top)]

    def sample(self,point):
        xyz = np.asarray(point)
        cell = tuple(int(np.clip(np.searchsorted(axis,x-1e-13,side="left")-1,0,len(axis)-2))
                     for axis,x in zip(self.axes,xyz,strict=True))
        index = self.cells[cell]
        if index<0:
            return None
        low,high = self.low[index],self.high[index]
        require(np.all((xyz>=low-1e-12)&(xyz<=high+1e-12)),"固定热探针超出编译网格")
        u = 2*np.clip((xyz-low)/(high-low),0.,1.)-1
        return index,np.prod((1+HEX8*u)/2,axis=1)

    def values(self,frame,temperature,motions):
        def at(p):
            if p is None:
                return None
            e,w = p
            return float(w@temperature[self.mesh.connectivity[e]]) if frame.active[e] else None

        motion = motions[frame.motion]
        if motion.kind=="deposit":
            nozzle = np.asarray(motion.position_at(frame.right_s)[:2])
        else:
            nozzle = self.end
        s = float(np.dot(nozzle-self.start,self.direction))
        behind = self.start+np.clip(s-.00075,.00001,self.length-.00001)*self.direction
        ahead = nozzle+.0012*self.direction
        upper = at(self.sample((*behind,self.base+self.gauge/2)))
        lower = at(self.sample((*behind,self.base-self.gauge/2)))
        result = {"surface_behind_K":at(self.sample((*behind,self.top))),
                  "interface_behind_K":at(self.sample((*behind,self.base))),
                  "substrate_near_front_K":at(self.sample((*ahead,self.base))),
                  "interface_gradient_K_m":(upper-lower)/self.gauge if None not in (upper,lower) else None}
        for i,probe in enumerate(self.fixed):
            result[f"fixed_{(10,50,90)[i//2]}_{'surface' if i%2 else 'interface'}_K"] = at(probe)
        return result


def common_physics(document):
    """Freeze physical inputs while permitting only mesh and clock changes."""
    from copy import deepcopy

    value = deepcopy(document)
    for k in ("geometry","project_id","title","solver","resources","baseline_evidence"):
        value.pop(k,None)
    for k in ("deposition","substrate"):
        value[recipe.KEY][k].pop("mesh_m")
    return project.identity(value)


def evaluate(path,windows,gauge):
    path = Path(path).resolve(strict=True)
    c = thermal_tracks.compile_document(project.read_project(path),path.parent)
    case = c.model
    require(getattr(case,"production",False),"选择常量材料的通用生产纯热比较项目")
    probes = Probes(c,gauge)
    t0 = time.monotonic()
    temperature = np.full(case.mesh.node_count,case.start_temperature)
    ledger = Ledger()
    trace = {}
    defect = 0.
    peak = -math.inf
    for frame in case.process.intervals:
        thermal,increment = energy_step(case,frame,temperature)
        temperature = thermal.temperature_K
        case.require_temperature_domain(temperature,frame.active)
        ledger += increment
        defect = max(defect,abs(increment.residual_J),abs(ledger.residual_J))
        maximum = float(np.max(temperature[case.physics.capacity>0]))
        peak = max(peak,maximum)
        if any(a<=frame.right_s<=b for a,b in windows):
            trace[frame.right_s] = {"active_peak_K":maximum,
                                  **probes.values(frame,temperature,case.process.motions)}
    require(defect<=ENERGY_ERROR_J and trace,"独立热平衡或窗口取样不完整")
    return {"file":str(path),"project_sha256":sha_file(path),"physical_input_identity":common_physics(c.doc),
            "mesh_sha256":case.definition.fingerprint(),"nodes":case.mesh.node_count,"solids":len(case.conn),
            "increments":case.steps,"clock_end_s":str(case.interval(case.steps).right_s),
            "dt_min_s":min(float(f.right_s-f.left_s) for f in case.process.intervals),
            "dt_max_s":max(float(f.right_s-f.left_s) for f in case.process.intervals),
            "birth_events":sum(bool(f.born.any()) for f in case.process.intervals),"solver_wall_s":time.monotonic()-t0,
            "peak_K":peak,"largest_energy_residual_J":defect,"cumulative_J":asdict(ledger),
            "factorizations":case.physics.factorizations,"geometry":probes.qualities,
            "comparison_rows":{str(k):v for k,v in trace.items()}}


def refinement_round(candidate,space_reference,time_reference,output,windows,gauge):
    from concurrent.futures import ProcessPoolExecutor, as_completed

    windows = tuple(tuple(map(Fraction,w)) for w in windows)
    files = {"candidate":candidate,"spatial_reference":space_reference,"time_reference":time_reference}
    result = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        pending = {pool.submit(evaluate,path,windows,gauge):key for key,path in files.items()}
        for future in as_completed(pending):
            key = pending[future]
            result[key] = row = future.result()
            print(f"{key}: {row['increments']} steps, {row['nodes']} nodes, {row['solver_wall_s']:.2f} s independent",flush=True)
    require(len({v["physical_input_identity"] for v in result.values()})==1,"细化前后物理输入发生变化")
    chosen,spatial,temporal = (result[k] for k in files)
    candidate_doc,spatial_doc,temporal_doc = (project.read_project(path) for path in files.values())
    require(candidate_doc["solver"]["explicit_time_edges_s"]==spatial_doc["solver"]["explicit_time_edges_s"]
            and candidate_doc[recipe.KEY]==temporal_doc[recipe.KEY]
            and candidate_doc["solver"].get("axis_refinements_m",{})==temporal_doc["solver"].get("axis_refinements_m",{}),
            "复核须分别保持相同完整时钟和相同空间网格")
    ambient = candidate_doc["boundaries"]["ambient_K"]
    space = differences(spatial,chosen,ambient,"space",windows)
    step = differences(temporal,chosen,ambient,"time",windows)
    body = {"schema":"APDL_SUBSTRATE_PRODUCTION_FINE_REFERENCE_V1","source":"INDEPENDENT_FE_ONLY",
            "publication_ready":space["pass"] and step["pass"],"predefined_limits":LIMITS,
            "energy_closure_bound_J":ENERGY_ERROR_J,"gradient_gauge_m":gauge,"case":result,
            "same_clock_further_spatial_refinement":space,"same_mesh_further_time_refinement":step,"MAPDL_launches":0}
    project.write_exclusive(project.output_directory(output),body)
    return body


def differences(reference,alternative,ambient,kind,windows):
    limit = LIMITS[kind]
    traces = [{Fraction(time):row for time,row in output["comparison_rows"].items()} for output in (reference,alternative)]
    ref,other = traces
    if kind=="space":
        require(ref.keys()==other.keys(),"空间对照要求相同输出时钟")
    overlap = ref.keys()&other.keys()
    rows = []
    rise = max(float(reference["peak_K"])-ambient,0.)
    cutoff = max(limit["temperature_abs_K"],limit["temperature_rel_rise"]*rise)
    for start,stop in windows:
        times = sorted(t for t in overlap if start<=t<=stop)
        require(times and times[0]==start and times[-1]==stop,"比较窗口未按共同物理时间覆盖")
        signals = {}
        for key in next(iter(ref.values())):
            values = [(ref[t][key],other[t][key]) for t in times if None not in (ref[t][key],other[t][key])]
            if not values:
                continue
            gradient = key.endswith("_K_m")
            alpha = max(limit["gradient_abs_K_m"],limit["gradient_rel"]*max(abs(v[0]) for v in values)) if gradient else cutoff
            errors = [abs(a-b) for a,b in values]
            signals[key] = {"common_active_samples":len(values),"max_absolute_difference":max(errors),
                            "rms_difference":math.sqrt(math.fsum(e*e for e in errors)/len(errors)),"limit":alpha,
                            "pass":max(errors)<=alpha}
        rows.append({"start_s":str(start),"end_s":str(stop),"common_endpoints":len(times),"errors":signals,
                     "pass":bool(signals) and all(a["pass"] for a in signals.values())})
    mapped0,mapped1 = (body["cumulative_J"]["laser_J"] for body in (reference,alternative))
    energy = abs(mapped1-mapped0)/mapped0
    return {"windows":rows,"full_mapped_laser_energy_relative_difference":energy,
            "mapped_laser_energy_limit":limit["absorbed_energy_rel"],
            "pass":all(r["pass"] for r in rows) and energy<=limit["absorbed_energy_rel"]}


def run(fine,medium,coarse,larger_step,output,windows,gauge):
    windows = tuple(tuple(map(Fraction,w)) for w in windows)
    require(windows and all(0<a<b for a,b in windows),"窗口起止必须是各模型共同的正时刻")
    files = {"fine":fine,"medium":medium,"coarse":coarse,"fine_larger_dt":larger_step}
    result = {}
    for label,path in files.items():
        result[label] = evaluate(path,windows,gauge)
        row = result[label]
        print(f"{label}: {row['increments']} steps, {row['nodes']} nodes, {row['solver_wall_s']:.2f} s independent",flush=True)
    require(len({v["physical_input_identity"] for v in result.values()})==1,"四个工况的物理输入不一致")
    require(result["fine"]["mesh_sha256"]!=result["fine_larger_dt"]["mesh_sha256"],
            "时步对照应有独立的单元激活步号")
    # The complete mesh hash includes activation step indices, so compare the
    # identical geometric parameters independently from that temporal index.
    require(project.read_project(fine)[recipe.KEY]==project.read_project(larger_step)[recipe.KEY],
            "时步比较的几何或空间网格发生变化")
    ambient = project.read_project(fine)["boundaries"]["ambient_K"]
    space = differences(result["fine"],result["medium"],ambient,"space",windows)
    coarse_diff = differences(result["medium"],result["coarse"],ambient,"space",windows)
    step = differences(result["fine"],result["fine_larger_dt"],ambient,"time",windows)
    body = {"schema":"APDL_SUBSTRATE_PRODUCTION_SENSITIVITY_V1","source":"INDEPENDENT_FE_ONLY",
            "publication_ready":space["pass"] and step["pass"],"predefined_limits":LIMITS,
            "energy_closure_bound_J":ENERGY_ERROR_J,"gradient_gauge_m":gauge,
            "case":result,"same_time_spatial_medium_to_fine":space,"same_time_spatial_coarse_to_medium":coarse_diff,
            "same_mesh_time_larger_to_fine":step,"MAPDL_launches":0}
    project.write_exclusive(project.output_directory(output),body)
    return body
