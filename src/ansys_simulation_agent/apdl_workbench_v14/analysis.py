"""Physical-clock sampling and source-labelled research outputs."""

import csv
from fractions import Fraction
from itertools import chain
from pathlib import Path

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_workbench import project
from ansys_simulation_agent.apdl_workbench_v12.apdl_post_macros import Style
from ansys_simulation_agent.apdl_workbench_v12.apdl_post_sources import File, Pair, Sequence

from . import spreadsheets


class AutoFitStyle(Style):
    def commands(self, structural):
        yield from super().commands(structural)
        yield "/AUTO,1"


class NativeSequence(Sequence):
    def __init__(self,dataset):
        self.dataset,self.candidate,self.evidence = dataset,dataset.candidate,dataset.evidence
        self.rows,self.pairs = [],{}
        if dataset.structural:
            for ordinal,row in enumerate(dataset.rows,1):
                paths = [dataset.work/f"hist{ordinal:03}.{suffix}" for suffix in ("db","rst")]
                pair = Pair(*(File(path,dataset.pins[str(path)]) for path in paths),"rst",Fraction(1))
                self.add(ordinal,row["event_id"],row["physical_time_s"],pair,
                         physical_step=row["physical_step"],role=row["role"])
        else:
            for step,point in enumerate(dataset.points,1):
                names = point.record["native_checkpoint"]
                pair = None
                if names:
                    paths = [point.work/f"check{dataset.model.tag(step)}.{ext}" for ext in ("db","rth")]
                    local = dataset.model.interval(step)
                    pair = Pair(*(File(path,names[path.name]["sha256"]) for path in paths),"rth",local.right_s-local.left_s)
                self.add(step,f"STEP_{step}",point.record["physical_time_s"],pair)


def finite(value):
    return float(value) if value is not None and np.isfinite(value) else None


def closest(frame, key, xyz, material=None):
    coordinates,values,ids,gauss = frame.samples(key,material)
    mask = np.flatnonzero(np.isfinite(values))
    require(len(mask)>0,f"{key} 没有匹配的已活动样本")
    i = mask[np.argmin(np.linalg.norm(coordinates[mask]-xyz,axis=1))]
    return int(ids[i]),int(gauss[i]),tuple(float(p) for p in coordinates[i])


def same_point(frame,key,reference):
    loc,values = frame.fields[key].location,frame.fields[key].data
    entity,point,_ = reference
    active_node,active_element = frame.selection()
    ids,live = (frame.node_ids,active_node) if loc=="node" else (frame.element_ids,active_element)
    matches = np.flatnonzero(ids==entity)
    require(len(matches)==1,"固定点的实体 ID 在某物理步改变")
    idx = matches[0]
    return finite(values[idx] if point==0 else values[idx,point-1]) if live[idx] else None


def point_duration(rows, key, threshold):
    duration, observed = 0.,0.
    for left,right in zip(rows,rows[1:]):
        a,b = left[key],right[key]
        dt = float(Fraction(right["time_exact_s"])-Fraction(left["time_exact_s"]))
        if a is None or b is None or dt<=0:
            continue
        observed += dt
        if a>=threshold and b>=threshold:
            duration += dt
        elif (a>=threshold)!=(b>=threshold):
            duration += dt*abs((max(a,b)-threshold)/(b-a))
    return {"temperature_threshold_K":threshold,"duration_at_or_above_s":duration,
            "observed_piecewise_linear_duration_s":observed,"begins_at_first_committed_sample":True}


def thermal_surfaces(model,step,temperature,center,radius,material):
    frame = model.interval(step)
    exposed = frame.convection_faces
    surface = np.intersect1d(exposed.ids,model.faces.up,assume_unique=True)
    owner = model.faces.owner[surface]-1
    if material is not None:
        same = model.definition.material_ids[owner]==material
        surface,owner = surface[same],owner[same]
    nodes = model.faces.nodes[surface]
    incident = model.definition.node_xyz_m[nodes]
    mask = np.linalg.norm(incident[:,:,:2]-center[:2],axis=-1)<=radius
    roi = temperature[np.unique(nodes[mask])]
    z_base = model.layout.origin[2]+model.layout.size[2]
    active = model.definition.connectivity[frame.active]
    top_of_base = np.abs(model.definition.node_xyz_m[:,2]-z_base)<=1e-10
    # An interface sample exists only after a live deposited element shares
    # the substrate plane. Reused material IDs do not hide a new print region.
    z = model.definition.node_xyz_m[:,2]
    added = active[np.max(z[active],axis=1)>z_base+1e-10]
    interface = np.unique(added[top_of_base[added]])
    if material is not None:
        by_material = model.definition.connectivity[frame.active & (model.definition.material_ids==material)]
        interface = np.intersect1d(interface,by_material)
    interface = interface[np.linalg.norm(model.definition.node_xyz_m[interface,:2]-center[:2],axis=1)<=radius]
    print_top = nodes[np.any(z[nodes]>z_base+1e-10,axis=1)]
    return {"nozzle_x_m":float(center[0]),"nozzle_y_m":float(center[1]),"nozzle_z_m":float(center[2]),
            "surface_ROI_max_K":finite(roi.max()) if roi.size else None,
            "surface_ROI_mean_K":finite(roi.mean()) if roi.size else None,
            "printed_exposed_top_max_K":finite(temperature[print_top].max()) if print_top.size else None,
            "joined_interface_ROI_mean_K":finite(temperature[interface].mean()) if interface.size else None}


def history(dataset, xyz, *, material=None, radius=0.001, threshold=None, field=None):
    xyz = np.asarray(xyz,dtype=float)
    require(xyz.shape==(3,) and np.isfinite(xyz).all() and np.isfinite(radius) and radius>0,
            "请输入有限的 XYZ 坐标和正 ROI 半径")
    if threshold is not None:
        require(not dataset.structural and np.isfinite(threshold) and threshold>0,"温度阈值需要正的 K 温度和热结果")
    final = dataset.frame(dataset.count-1)
    fields = [field] if field else (["fibre","transverse","U","warpage"] if dataset.structural else
        ["temperature","alpha","alpha_rate","gradient_z","hgen"])
    if field:
        require(field in final.fields,"所选物理量不属于该结果")
    probes = [(key,closest(final,key,xyz,material)) for key in fields
              if key in final.fields and np.isfinite(final.samples(key,material)[1]).any()]
    require(probes,"该区域没有相应的固定材料点")
    rows = []
    previous = None
    for index in range(dataset.count):
        frame = dataset.frame(index)
        point = {key:same_point(frame,key,ref) for key,ref in probes}
        time = Fraction(frame.time)
        row = {"time_exact_s":str(time),"time_s":float(time),"event":frame.event,"source_sha256":frame.source_sha256,
               "source":frame.source,**point}
        if not dataset.structural:
            inc = dataset.model.interval(index+1)
            motion = dataset.model.process.motions[inc.motion]
            center = np.asarray(motion.position_at(inc.right_s))
            row.update(thermal_surfaces(dataset.model,index+1,frame.fields["temperature"].data,center,radius,material))
            row["path_kind"] = motion.kind
            row["material_point_rate_K_s"] = ((row["temperature"]-previous["temperature"])/float(time-Fraction(previous["time_exact_s"]))
                if previous and row.get("temperature") is not None and previous.get("temperature") is not None else None)
            surface = frame.metadata["native_surfaces"]
            row.update({key+"_cumulative":value for key,value in frame.metadata["cumulative"].items()})
            row["convection_J_increment"] = surface.get("convection_J")
            row["radiation_J_increment"] = surface.get("radiation_J")
        rows.append(row)
        previous = row
    return {"dataset":dataset.key,"identity":dataset.identity,"material":material,"sample_coordinate_m":xyz.tolist(),
            "probes":[{"field":key,"unit":final.fields[key].unit,"location":final.fields[key].location,"entity_id":p[0],
                       "integration_point":p[1],"actual_xyz_m":p[2]} for key,p in probes],
            "roi_definition":"露出顶表面节点与连续喷嘴物理步终点的 XY 距离",
            "roi_radius_m":radius,"rows":rows,
            "hold":point_duration(rows,"temperature",threshold) if threshold is not None and "temperature" in rows[0] else None}


def compare(left,right,xyz,field,material=None):
    lhs,rhs = [history(d,xyz,field=field,material=material) for d in (left,right)]
    def keyed(series):
        counts = {}
        for row in series["rows"]:
            counts.setdefault(row["time_exact_s"],[]).append(row)
        return counts
    a,b = keyed(lhs),keyed(rhs)
    rows = []
    for time in sorted(a.keys()&b.keys(),key=Fraction):
        l,r = a[time],b[time]
        # A release can emit a before/after result at the same time.
        for first,second in zip(l,r) if len(l)==len(r)==1 else (
                (one,two) for one in l for two in r if event_role(one["event"])==event_role(two["event"])):
            u,v = first[field],second[field]
            if u is not None and v is not None:
                rows.append({"time_exact_s":time,"time_s":float(Fraction(time)),"left_event":first["event"],
                    "right_event":second["event"],"left":u,"right":v,"signed_difference":v-u,
                    "left_sha256":first["source_sha256"],"right_sha256":second["source_sha256"]})
    require(rows,"两个结果没有可直接比较的共同物理时刻或活动点")
    gaps = np.asarray([row["signed_difference"] for row in rows])
    return {"field":field,"unit":lhs["probes"][0]["unit"],"left_probes":lhs["probes"],"right_probes":rhs["probes"],
            "left":lhs["identity"],"right":rhs["identity"],"comparison":"EXACT_SHARED_PHYSICAL_CLOCK",
            "absolute_max":float(np.abs(gaps).max()),"RMS":float(np.sqrt(np.mean(gaps*gaps))),"rows":rows}


def event_role(event):
    return "_".join(event.split("_")[1:-1])


def common_scale(frames,field,material=None):
    units = {frame.fields[field].unit for frame in frames}
    require(len(units)==1,"比较变量的量纲不同")
    intervals = []
    for frame in frames:
        _,values,_,_ = frame.samples(field,material)
        verified = values[np.isfinite(values)]
        require(verified.size>0,"该工况没有活动的比较值")
        intervals.append((verified.min(),verified.max()))
    lo,hi = min(x for x,_ in intervals),max(y for _,y in intervals)
    return {"min":float(lo),"max":float(hi),"unit":next(iter(units))}


def field_comparison(frames, field, destination, *, material=None, section=None):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from ansys_simulation_agent.apdl_workbench import visual

    target = project.output_directory(destination)
    bounds = common_scale(frames,field,material)
    values,_ = visual.display_scale(np.array([bounds["min"],bounds["max"]]),bounds["unit"])
    xyz = np.concatenate([f.xyz_m[f.selection(material)[0]] for f in frames])*1000
    target.mkdir(parents=True,exist_ok=False)
    samples = []
    for i,frame in enumerate(frames,1):
        chart = Figure(figsize=(7,5))
        FigureCanvasAgg(chart)
        ax = visual.draw_field(chart,frame,field,material=material,section=section,limits=tuple(values),mesh=False)
        visual.equal_box(ax,xyz)
        image = target/f"case_{i}.png"
        chart.savefig(image,dpi=300)
        samples.append({"image":str(image),"dataset":frame.dataset,"event":frame.event,
                        "time_exact_s":frame.time,"source":frame.source,"source_sha256":frame.source_sha256})
    report = {"scale_in_source_units":bounds,"bounds_mm":[xyz.min(axis=0).tolist(),xyz.max(axis=0).tolist()],
              "quantity":field,"material":material,"section_in_mm":section,"frames":samples}
    project.write_exclusive(target/"COMPARISON.json",report)
    return report


def export(table,path):
    dest = project.output_directory(path)
    rows = table["rows"]
    header = list(dict.fromkeys(chain.from_iterable(row.keys() for row in rows)))
    require(header and not dest.exists(),"请选择新文件且结果表不能为空")
    dest.parent.mkdir(parents=True,exist_ok=True)
    metadata = {key:value for key,value in table.items() if key!="rows"}
    if dest.suffix.lower()==".xlsx":
        spreadsheets.write(dest,{"History":[header,*[[row.get(key) for key in header] for row in rows]],
             "Provenance":[["item","controlled_value"],*[[k,project.encoded(v).decode("utf-8").strip()] for k,v in metadata.items()]]})
    elif dest.suffix.lower()==".csv":
        sidecar = dest.with_suffix(".metadata.json")
        require(not sidecar.exists(),"CSV 谱系文件已存在")
        with dest.open("x",encoding="utf-8-sig",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=header)
            writer.writeheader()
            writer.writerows(rows)
        project.write_exclusive(sidecar,metadata)
    else:
        require(dest.suffix.lower() in {".png",".pdf"},"可导出 CSV、XLSX、PNG、PDF")
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        chart = Figure(figsize=(7,4),layout="constrained")
        FigureCanvasAgg(chart)
        axes = chart.subplots()
        series = ("left","right") if "comparison" in table else tuple(p["field"] for p in table["probes"][:1])
        area = table.get("unit") or table["probes"][0]["unit"]
        for name in series:
            axes.plot([row["time_s"] for row in rows],[np.nan if row[name] is None else row[name] for row in rows],label=name)
        axes.set(xlabel="Physical time (s)",ylabel=area)
        axes.legend(frameon=False)
        with dest.open("xb") as stream:
            chart.savefig(stream,format=dest.suffix[1:].lower(),dpi=300)
    return dest
