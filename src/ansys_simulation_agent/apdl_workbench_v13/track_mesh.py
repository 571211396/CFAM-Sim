"""Compile conforming strips with independent height on a shared substrate lattice."""

from fractions import Fraction
import math
from types import SimpleNamespace

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import Mesh, require
from ansys_simulation_agent.apdl_platform_phase6 import cases, geometry
from ansys_simulation_agent.apdl_workbench import project
from ansys_simulation_agent.apdl_workbench_v12 import beams, model
from ansys_simulation_agent.deposition.surface import exposed_faces
from ansys_simulation_agent.models.thermal_block import StructuredThermalBlock

from . import recipe
from . import production_geometry as big
from .mesh import partition


def axes(layout, limit=model.SPARSE_LATTICE, refinements=None):
    xy_bounds = [(track.corners().min(axis=0), track.corners().max(axis=0)) for track in layout.tracks]
    xy = []
    for i in range(2):
        lower, upper = layout.origin[i], layout.origin[i] + layout.size[i]
        bounds = [(max(lower, lo[i]), min(upper, hi[i])) for lo, hi in xy_bounds]
        edges = [lower, upper, *(x for pair in bounds for x in pair)]
        patches = (refinements or {}).get("xy"[i],[])
        if patches:
            require(all(len(p)==3 and lower<=p[0]<p[1]<=upper and 0<p[2] for p in patches),
                    "局部网格作用范围必须在基板内，且网格上限大于零")
            anchors = sorted(set(edges+[value for patch in patches for value in patch[:2]]))
            coords = [anchors[0]]
            for left,right in zip(anchors,anchors[1:]):
                if right-coords[-1]<=recipe.TOL:
                    continue
                left = coords[-1]
                center = (left+right)/2
                spacing = min(layout.base_mesh[i],layout.print_mesh[i]) if any(lo<=center<=hi for lo,hi in bounds) else layout.base_mesh[i]
                spacing = min([spacing,*[p[2] for p in patches if p[0]<=center<=p[1]]])
                count = max(1,math.ceil((right-left)/spacing-1e-12))
                require(len(coords)+count<=limit,"局部细化超出坐标轴预算")
                coords.extend(np.linspace(left,right,count+1)[1:])
            axis = np.asarray(coords)
        else:
            axis = partition(edges, layout.base_mesh[i], layout.print_mesh[i], bounds)
        axis[0], axis[-1] = lower, upper
        xy.append(axis)
    bottom = float(layout.origin[2])
    z = list(partition([bottom, bottom+layout.size[2]], layout.base_mesh[2], layout.base_mesh[2], ()))
    require(len(z)>1, "基板厚度小于可分辨网格尺寸")
    levels = [len(z)-1]
    tops = {}
    for track in layout.tracks:
        tops.setdefault(track.layer,set()).add(track.start[2])
    for index,height in enumerate(layout.heights,1):
        next_plane = z[-1] + height
        segment = partition([z[-1],next_plane,*tops[index]],layout.print_mesh[2],layout.print_mesh[2],())
        require(len(segment)>1, "打印层高小于可分辨网格尺寸")
        segment[-1] = next_plane
        z.extend(segment[1:])
        levels.append(len(z)-1)
        require(len(z) <= limit, "Z 网格轴超出编译规模")
    grid = [*xy, np.asarray(z)]
    # Reject precision-degenerate cells before allocating topology or assigning volume.
    require(all(len(a)>=2 and np.all(np.diff(a)>recipe.TOL) for a in grid)
            and math.prod(map(len, grid)) <= limit,
            f"共节点结构化网格超出 {limit:,} 格点预算，或存在无法分辨的微小单元")
    return grid, levels


def compile_occupancy(block, levels, layout, motions, settings):
    xyz = block.node_coordinates_m
    conn = np.asarray(block.solid_connectivity)-1
    corners = xyz[conn]
    center = corners.mean(axis=1)
    volume = np.prod(np.ptp(corners, axis=1), axis=1)
    layer_size = block.nx * block.ny
    base_count = levels[0]*layer_size
    support = SimpleNamespace(layer=0, name="substrate", material=layout.base_material,
                              fiber_angle_deg=layout.base_angle)
    base_cell = geometry.Cell(support, Fraction(0), geometry.orientation(support), True, None)
    owned = dict.fromkeys(range(base_count), base_cell)
    assigned = {(m.track.layer, m.track.name): (i, m) for i,m in enumerate(motions) if m.track}
    overlaps = []
    for track in sorted(layout.tracks, key=lambda t: not t.prebuilt):
        key = track.layer, track.name
        if track.prebuilt:
            motion_index, motion = None, None
            physical = cases.track({"layer": track.layer, "track": track.name, "material": track.material,
                                    "width_m": track.width, "fiber_angle_deg": track.fiber_angle})
        else:
            motion_index, motion = assigned[key]
            physical = motion.track
        left = levels[track.layer-1] * layer_size
        top = int(np.searchsorted(block.z_coordinates_m, track.start[2] - recipe.TOL))
        require(top <= levels[track.layer] and abs(block.z_coordinates_m[top]-track.start[2]) <= recipe.TOL,
                "单道顶面没有对应网格平面")
        right = top * layer_size
        start, end = np.asarray(track.start[:2]), np.asarray(track.end[:2])
        delta = end-start
        length = np.linalg.norm(delta)
        tangent = delta / length
        rel = center[left:right,:2] - start
        run = rel @ tangent
        side = rel @ np.array([-tangent[1],tangent[0]])
        hits = np.flatnonzero((run>0.) & (run<length) & (abs(side)<=track.width/2+recipe.TOL))
        require(len(hits)>0, f"第 {track.layer} 层第 {track.number} 道没有网格单元，请细化道宽及长度方向")
        rotation = geometry.orientation(physical)
        for j in hits:
            eid = int(left+j)
            if eid in owned:
                owner = owned[eid]
                require(settings == "FIRST_DEPOSITION_OWNS_CELL" or owner.track.material == physical.material,
                        "不同材料重叠。请选择明确的先占据归属规则，或调整道间距")
                overlaps.append({"template_cell": eid+1, "layer":track.layer, "owner":owner.track.name,
                                 "later_track":track.name, "volume_m3":float(volume[eid]),
                                 "owner_material":owner.track.material,"later_material":physical.material})
                continue
            arrival = Fraction(0)
            if motion is not None:
                ratio = Fraction(f"{run[j]/length:.12f}")
                require(0 < ratio < 1, "出生位置接近打印端点，超出时钟分辨率")
                arrival = motion.left_s + (motion.right_s-motion.left_s)*ratio
            owned[eid] = geometry.Cell(physical, arrival, rotation, track.prebuilt, motion_index)
    require(any(not c.existing for c in owned.values()), "全部打印体积已存在或被占据，当前模型无材料出生")
    for eid, entry in owned.items():
        if eid < base_count:
            continue
        lower = owned.get(eid-layer_size)
        require(lower is not None and lower.time_s <= entry.time_s,
                f"第 {entry.track.layer} 层 {entry.track.name} 存在无实体支撑的单元。请检查搭接、铺放顺序和网格")
    ordered = np.array(sorted(owned))
    elements = tuple(owned[i] for i in ordered)
    require(math.isclose(float(volume[:base_count].sum()), float(layout.size.prod()), rel_tol=1e-11),
            "基板网格体积与独立实体尺寸不一致")
    return xyz, conn[ordered], elements, volume[ordered], overlaps


def compile_process(layout, doc):
    channel = doc["solver"].get("thermal_channel","SMALL")
    require(channel in {"SMALL",big.CHANNEL},"无法识别基板热求解通道")
    production = channel == big.CHANNEL
    require(not production or doc["mode"]=="DEPOSITION_THERMAL",
            "本生产通道支持常量热物性纯热。固化和顺序结构可切换到小模型通道")
    independent = doc["solver"].get("independent_refinement",False)
    require(type(independent) is bool and (production or not independent),"细化参考只用于通用生产纯热")
    bound = (big.REFERENCE_LIMITS if independent else
             (big.LATTICE_LIMIT,big.NODE_LIMIT,big.SOLID_LIMIT,big.STEP_LIMIT,big.NODE_STEP_LIMIT))
    patches = doc["solver"].get("axis_refinements_m",{})
    require(set(patches)<={"x","y"} and (production or not patches),"局部网格仅支持生产路线的 X、Y 分区")
    grid, levels = axes(layout,bound[0] if production else model.SPARSE_LATTICE,patches)
    events = [dict(row) for row in layout.events]
    doc["path"] = {"format": "events_si", "events": events}
    doc["geometry"] = {"axes_m": {name:a.tolist() for name,a in zip("xyz",grid,strict=True)}}
    doc["existing"] = []
    system = doc["laser_system"]
    heads = beams.bind(doc)
    motions = tuple(cases.declared_motion(events))
    max_step = recipe.duration(doc["solver"]["max_step_s"], "最大时间增量")
    require(max_step > 0, "最大时间增量必须大于零")
    rough_steps = sum(math.ceil((m.right_s-m.left_s)/max_step) for m in motions)
    block = StructuredThermalBlock.from_coordinate_axes(*grid)
    step_limit = bound[3] if production else model.SPARSE_INTERVALS
    require(rough_steps <= step_limit, f"工艺时钟超过 {step_limit:,} 个增量")
    require(doc["overlap_policy"] in {"SAME_MATERIAL_FIRST_WINS", "FIRST_DEPOSITION_OWNS_CELL"},
            "未知的打印体积归属规则")
    xyz, conn, cells, volumes, overlaps = compile_occupancy(block, levels, layout, motions, doc["overlap_policy"])
    specs, source_edges, nozzle = beams.prepare(system,grid,motions,events)
    births = {c.time_s for c in cells}
    ticks = geometry.timeline(motions,births,max_step)
    # For a source discontinuity, split the existing time increment. Birth times
    # remain tied to the continuous nozzle path in every laser configuration.
    ticks = sorted(set(ticks) | source_edges)
    if "explicit_time_edges_s" in doc["solver"]:
        explicit = [recipe.duration(x,"共同物理时钟") for x in doc["solver"]["explicit_time_edges_s"]]
        must_include = births | source_edges | {Fraction(0),*(motion.right_s for motion in motions)}
        require(production and explicit==sorted(set(explicit)) and explicit[0]==0
                and explicit[-1]==motions[-1].right_s and must_include<=set(explicit)
                and all(r-l<=max_step for l,r in zip(explicit,explicit[1:])),
                "共同物理时钟必须包含所有出生、热源与工艺事件边界，并遵守最大时间步长")
        ticks = explicit
    count = len(ticks)-1
    require(rough_steps <= count <= step_limit and (production or count*len(cells) <= model.SPARSE_CELL_STEPS),
            "真实出生、路径和光束时钟超过离线增量或单元×增量预算")
    require(all(float(b-a)>1e-12 for a,b in zip(ticks,ticks[1:])), "载荷和出生事件过于接近，时间分辨率不足")
    slots = {t: i+1 for i,t in enumerate(ticks[:-1])}
    active_steps = np.array([0 if c.existing else slots[c.time_s] for c in cells],dtype=np.int64)
    regions = np.array(["substrate" if c.track.layer == 0 else
                       f"layer{c.track.layer}/{c.track.name}/{'existing' if c.existing else 'deposited'}" for c in cells])
    eids = np.arange(1,len(cells)+1)
    mesh = Mesh(np.arange(1,len(xyz)+1), xyz, eids, conn, np.array([c.track.material for c in cells]),
                regions, np.stack([c.rotation for c in cells]), volumes, active_steps)
    if production:
        packed = project.compact(geometry.Process(mesh,cells,motions,(),tuple(overlaps)))
        mesh = packed.mesh
        nodes = len(mesh.node_ids)
        require(nodes<=bound[1] and len(cells)<=bound[2] and nodes*count<=bound[4],
                "网格、参考矩阵或全历程温度证据超过生产通道的联合规模预算")
        surface = big.Faces(mesh,cells,count)
    else:
        surface = SimpleNamespace(element_count=len(cells),solid_connectivity=(conn+1).tolist(),node_coordinates_m=xyz)
    frames, cursor = [], 0
    for i,(left,right) in enumerate(zip(ticks,ticks[1:]),1):
        while motions[cursor].right_s <= left:
            cursor += 1
        active, born = active_steps<=i, active_steps==i
        if i==1 or born.any():
            sides = surface.exposed(i) if production else exposed_faces(surface, eids[active])
        require(not born.any() or motions[cursor].kind == "deposit", "空走或等待产生了无效的材料出生")
        frames.append(geometry.Interval(i,left,right,cursor,active,born,sides,{},{}))
    process = project.compact(geometry.Process(mesh,cells,motions,tuple(frames),tuple(overlaps)))
    loaded, totals = beams.map_loads(process,grid,specs,nozzle,indexed=surface if production else None)
    return loaded, heads, totals
