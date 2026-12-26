"""Shape-aware spatial qualification for the SOLID185 subcell channel."""

from collections import Counter
from functools import cached_property
from itertools import product
from math import prod
from types import SimpleNamespace

import numpy as np
import psutil
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from ansys_simulation_agent.apdl_platform_phase3.history import Mesh, require
from ansys_simulation_agent.apdl_platform_phase3.replay import GAUSS8, HEX8, Projection, atomic_npz
from ansys_simulation_agent.apdl_platform_phase5.material import strain_transform
from ansys_simulation_agent.apdl_platform_phase6 import native_structure, structural_transfer
from ansys_simulation_agent.apdl_platform_phase6.replay import gauges
from ansys_simulation_agent.apdl_platform_phase6.solid_reference import ElasticFields
from ansys_simulation_agent.apdl_platform_phase6.subcells import Subcells, split_hex8
from ansys_simulation_agent.apdl_platform_smp.surface import save_lines
from ansys_simulation_agent.apdl_workbench import project

from . import structure


BRICK_ASPECT_WARNING = 20.0  # MAPDL 2025 R1 default aspect-ratio warning threshold
LEVELS = (2, 4, 8, 16, 32)
REFERENCE_BYTES_PER_CELL = 112 * 1024
GAUSS_PAIRS = tuple((np.flatnonzero(GAUSS8[:, axis] > 0),
    [int(np.argmin(np.linalg.norm(GAUSS8 - point, axis=1)))
     for point in GAUSS8[GAUSS8[:, axis] > 0] * np.where(np.arange(3) == axis, -1, 1)]) for axis in range(3))


class ReferenceHistory(structure.SelectedMechanics):
    def response(self, state, step, time, role, T, alpha):
        if (not state.released and role == "PRE_EVENT"
                and self.schedule.clamped == ({"face": "all", "dofs": ["UX", "UY", "UZ"]},)):
            # For an exact all-DOF zero fixture, only these fields are used for
            # reference formation. The selected endpoint solves still compute reaction and stress.
            return SimpleNamespace(role=role, time_s=time, step=step,
                                   mechanical_active=state.arrays["mechanical_active"].copy(),
                                   temperature_at_points_K=self.points.temperatures(T),
                                   displacement_m=np.zeros_like(state.arrays["displacement_m"]))
        return super().response(state, step, time, role, T, alpha)


class RectangularReference:
    """Assemble the same B̄ equation with uniform subcell stiffness and sparse ordering."""

    def __init__(self, mesh):
        self.mesh = mesh
        self.points = Projection(mesh, "gauss8")
        xyz = mesh.node_xyz_m[mesh.connectivity]
        left, right = xyz.min(axis=1), xyz.max(axis=1)
        require(np.array_equal(xyz, np.where(HEX8 > 0, right[:, None], left[:, None])),
                "解析 Jacobian 仅适用于共形正交实体砖")
        self.inverse_jacobian = 2/(right-left)
        self.transform = np.stack([strain_transform(axis) for axis in mesh.axes])
        self.dofs = (mesh.connectivity[..., None]*3 + np.arange(3)).reshape(-1, 24).astype(np.int32)

    @property
    def gradient(self):
        basis = 1 + GAUSS8[:, None, :]*HEX8
        natural = np.stack([HEX8[:, axis]*np.prod(np.delete(basis, axis, axis=-1), axis=-1)/8
                            for axis in range(3)], axis=-1)
        d = natural * self.inverse_jacobian[:, None, None, :]
        B = np.zeros((len(self.inverse_jacobian), 8, 6, 24))
        for row, dof, direction in ((0,0,0),(1,1,1),(2,2,2),(3,0,1),(3,1,0),
                                    (4,1,2),(4,2,1),(5,0,2),(5,2,0)):
            B[:, :, row, dof::3] = d[:, :, :, direction]
        return B

    @cached_property
    def bbar(self):
        B = self.gradient
        trace = B[:, :, :3].sum(axis=2)
        mean = np.einsum("eq,eqj->ej", self.points.volume_m3, trace) / self.mesh.volume_m3[:, None]
        B[:, :, :3] += (mean[:, None] - trace)[:, :, None] / 3.
        return B

    def solve(self, live, fixed, compliance_local, eigenstrain, *, formulation):
        require(formulation in {"BBAR", "FULL"} and live.dtype == bool and live.any()
                and live.shape == self.mesh.element_ids.shape, "独立结构积分或活动域无效")
        el = np.flatnonzero(live)
        D = self.transform[el]
        local = compliance_local[el,0]
        require(np.isfinite(local).all() and np.array_equal(compliance_local[el], np.broadcast_to(local[:,None], (len(el),8,6,6))),
                "结构子单元必须具有精确均匀的材料柔度")
        C = np.einsum("eri,ers,esj->eij", D, np.linalg.inv(local), D)
        B = self.bbar if formulation == "BBAR" else self.gradient
        if not live.all():
            B = B[el]
        weights = self.points.volume_m3[el]
        eigen = eigenstrain[el]
        require(np.isfinite(eigen).all(), "本征应变缺失")
        dofs = self.dofs[el]
        present = np.unique(dofs)
        constrained = np.array(sorted(fixed), dtype=np.int32)
        require(np.isin(constrained, present).all(), "约束引用了非活动节点")
        free = np.setdiff1d(present, constrained, assume_unique=True)
        u = np.zeros(self.mesh.node_xyz_m.size)
        u[constrained] = [fixed[i] for i in constrained]
        if free.size or np.any(u):
            stiffness = np.empty((len(el),24,24))
            equivalent = np.empty((len(el),24))
            for start in range(0,len(el),4096):
                part = slice(start,start+4096)
                stiffness[part] = np.einsum("eqci,ecd,eqdj,eq->eij", B[part],C[part],B[part],weights[part],optimize=True)
                equivalent[part] = np.einsum("eqci,ecd,eqd,eq->ei", B[part],C[part],eigen[part],weights[part],optimize=True)
            matrix = coo_matrix((stiffness.ravel(), (np.repeat(dofs,24,axis=1).ravel(),
                                np.tile(dofs,(1,24)).ravel())), shape=(len(u),len(u))).tocsc()
            del stiffness
            force = np.zeros_like(u)
            np.add.at(force,dofs.ravel(),equivalent.ravel())
            if free.size:
                system = matrix[free,:][:,free].tocsc()
                factor = splu(system,permc_spec="MMD_AT_PLUS_A",diag_pivot_thresh=0.,options={"SymmetricMode":True})
                u[free] = factor.solve((force-matrix@u)[free])
                del factor, system
            residual = matrix@u-force
            maximum = float(np.max(np.abs(residual[free]),initial=0.))
            require(np.isfinite(u).all() and maximum <= max(1e-9,1e-8*float(np.abs(force).max())), "独立结构力平衡未通过")
        else:
            maximum = 0.
        strain = np.full_like(eigenstrain,np.nan)
        stress = np.full_like(eigenstrain,np.nan)
        strain[el] = np.einsum("eqcj,ej->eqc",B,u[dofs])-eigen
        stress[el] = np.einsum("eij,eqj->eqi", C, strain[el])
        if not free.size and not np.any(u):
            residual = np.zeros_like(u)
            forces = np.einsum("eqci,eqc,eq->ei",B,stress[el],weights,optimize=True)
            np.add.at(residual,dofs.ravel(),forces.ravel())
        reaction = np.zeros_like(u)
        reaction[constrained] = residual[constrained]
        energy = float(.5*np.einsum("eqc,eqc,eq->",stress[el],strain[el],weights))
        return ElasticFields(u.reshape(-1,3),stress,strain,reaction.reshape(-1,3),maximum,energy)


def representative_steps(model):
    bounds = [m for m in model.process.motions if m.kind == "deposit"]
    if not bounds:
        return {max(1, model.steps//2), model.steps}
    first, last = bounds[0].left_s, bounds[-1].right_s
    intervals = model.process.intervals
    final = intervals[-1].right_s
    desired = {(first+last)/2, last, (last+final)/2, final}
    return {min(intervals, key=lambda q: abs(q.right_s-t)).index for t in desired}


def trace(dataset, steps=None):
    model = dataset.model
    mode, library, fixed, schedule, decision = structure.previous._case_policy(dataset)
    selected = set(steps) | {dataset.count} if steps is not None else representative_steps(model)
    require(all(type(i) is int and 1 <= i <= dataset.count for i in selected) and len(selected) <= 135,
            "结构输出超出正式物理时钟或 SOLVE 保护")
    history = ReferenceHistory(model.definition, library, schedule, dataset.identity, selected)
    graph, outputs = [], []
    gradients = np.zeros((2, 3))
    steps_seen = 0
    peak_active = 0
    born = np.zeros(len(model.conn), dtype=bool)
    for increment in dataset.increments():
        events = []
        endpoint = history.advance(increment, event_sink=events.extend)
        steps_seen += 1
        birth = increment.active & ~born
        if np.any(birth):
            graph.append({"event_id": f"{len(graph)+1:04}_MATERIAL_BIRTH_{increment.step:04}",
                          "role": "MATERIAL_BIRTH", "physical_step": increment.step,
                          "physical_time_s": str(increment.left_s),
                          "born_thermal_elements": model.definition.element_ids[birth].tolist(),
                          "joint_sha256": increment.joint_sha256,
                          "released": schedule.release_s is not None and schedule.release_s < increment.left_s,
                          "qualification": "HISTORY_REFERENCE_ONLY"})
            born |= birth
        release_here = any(s.role == "AFTER_RELEASE" and s.time_s == increment.right_s for s in events)
        if increment.step in selected and not release_here:
            events.append(endpoint)
        # Use the full source, including states that are not emitted to MAPDL.
        active = increment.active
        T = history.points.temperatures(increment.temperature_K)[active]
        A = increment.alpha[active]
        for axis, (high, low) in enumerate(GAUSS_PAIRS):
            # Pair opposite Gauss points along this axis at identical tangential coordinates.
            gradients[0, axis] = max(gradients[0, axis], np.max(np.abs(T[:, high]-T[:, low]), initial=0.))
            cure = np.nan_to_num(A[:, high]-A[:, low], nan=0.)
            gradients[1, axis] = max(gradients[1, axis], np.max(np.abs(cure), initial=0.))
        peak_active = max(peak_active, int(np.count_nonzero(history.state.arrays["mechanical_active"])))
        for state in events:
            released = schedule.release_s is not None and (state.time_s > schedule.release_s or
                state.time_s == schedule.release_s and state.role not in {"PRE_EVENT", "BEFORE_RELEASE"})
            event = {"event_id": f"{len(graph)+1:04}_{state.role}_{state.step:04}", "role": state.role,
                     "physical_step": state.step, "physical_time_s": str(state.time_s), "joint_sha256": increment.joint_sha256,
                     "released": released, "qualification": "HISTORY_REFERENCE_ONLY"}
            graph.append(event)
            if state.role not in {"PHYSICAL_ENDPOINT", "BEFORE_RELEASE", "AFTER_RELEASE"}:
                continue
            if not state.mechanical_active.any():
                event["qualification"] = "EMPTY_PRE_GEL_DOMAIN"
                continue
            reference = float(np.max(np.abs(state.reference_strain[state.mechanical_active])))
            require(reference <= 1e-14, f"{event['event_id']} 的非零参考位移需单独核验原生映射")
            event["max_abs_reference_strain"] = reference
            outputs.append((event, state))
    require(steps_seen == dataset.count and outputs and outputs[-1][0]["physical_step"] == dataset.count,
            "历史链或终态不完整")
    require(len(outputs) <= 137, "超过原生结构 SOLVE 上限")
    final = history.state.arrays
    events = Counter(t for t in final["formation_time_s"].tolist() if t)
    return SimpleNamespace(mode=mode, library=library, fixed=fixed, schedule=schedule, decision=decision,
        outputs=outputs, graph=graph, shape=np.ptp(model.definition.node_xyz_m[model.definition.connectivity], axis=1),
        max_gauss_span={"temperature_K": gradients[0].tolist(), "alpha": gradients[1].tolist()},
        peak_mechanical_parents=peak_active, formation_times=dict(events), parent_state=final, steps_seen=steps_seen)


def geometry(shape, subdivisions):
    require(len(subdivisions) == 3 and all(n in LEVELS for n in subdivisions), "每个结构方向至少保留两个 Gauss 半域")
    size = shape / subdivisions
    ratio = size.max(axis=1) / size.min(axis=1)
    return {"subdivisions": list(subdivisions), "elements": len(size)*prod(subdivisions),
            "min_child_edge_m": size.min(axis=0).tolist(), "max_child_edge_m": size.max(axis=0).tolist(),
            "max_brick_aspect_ratio": float(ratio.max()), "parents_at_or_above_warning_limit": int((ratio >= BRICK_ASPECT_WARNING).sum())}


def split_thickness_slabs(source, z_slabs, level):
    """Vary Z divisions across whole horizontal slabs while keeping X/Y face topology."""
    require(level in LEVELS, "厚向层带划分须保留两个 Gauss 半域")
    z = source.node_xyz_m[source.connectivity, 2]
    low, high = z.min(axis=1), z.max(axis=1)
    target = np.zeros(len(low), dtype=bool)
    for a,b in z_slabs:
        mask = (low == a) & (high == b)
        require(mask.any(), "局部厚向细化必须对应完整母网格层带")
        target |= mask
    subsets = []
    for mask, split in ((~target, 2), (target, level)):
        original = np.flatnonzero(mask)
        if original.size:
            portion = Mesh(source.node_ids, source.node_xyz_m, source.element_ids[mask], source.connectivity[mask],
                           source.material_ids[mask], source.regions[mask], source.axes[mask],
                           source.volume_m3[mask], source.first_active_step[mask])
            subsets.append((original, split_hex8(portion, (2,2,split))))
    require(subsets, "厚向层带子网格为空")
    coordinates, used, inverse = np.unique(np.concatenate([local.mesh.node_xyz_m for _,local in subsets]),
                                             axis=0,return_index=True,return_inverse=True)
    parent = np.concatenate([original[local.parent_index] for original,local in subsets])
    owner = np.concatenate([original[local.node_parent] for original,local in subsets])[used]
    weights = np.concatenate([local.node_shape for _,local in subsets])[used]
    gp = np.concatenate([local.parent_gauss_index for _,local in subsets])
    node_offsets = np.cumsum([0]+[len(local.mesh.node_ids) for _,local in subsets])
    connectivity = inverse[np.concatenate([local.mesh.connectivity+offset for (_,local),offset in zip(subsets,node_offsets[:-1],strict=True)])]
    volume = np.concatenate([local.mesh.volume_m3 for _,local in subsets])
    count = np.bincount(parent*8+gp, minlength=8*len(low)).reshape(-1,8)
    require(np.array_equal(count,np.broadcast_to(np.where(target,level//2,1)[:,None],count.shape))
            and np.allclose(np.bincount(parent,weights=volume),source.volume_m3,rtol=2e-14,atol=0.),
            "局部细化改变了 Gauss 半域归属或母单元体积")
    mesh = Mesh(np.arange(1,len(coordinates)+1), coordinates, np.arange(1,len(parent)+1), connectivity,
                source.material_ids[parent], source.regions[parent], source.axes[parent], volume,
                source.first_active_step[parent])
    return Subcells(mesh, parent, gp, source, owner, weights)


def measure(mesh, solution, live):
    result = structural_transfer.referenced_components(mesh, solution, live)
    warpage = result["detrended_top_warpage"]
    if result["top_line_curvature_per_m"] is None and warpage and warpage["small_slope_curvature_xx_xy_yy_1_m"]:
        result["top_line_curvature_per_m"] = warpage["small_slope_curvature_xx_xy_yy_1_m"][0]
        result["curvature_definition"] = "TOP_SURFACE_QUADRATIC_FIT_XX"
    return result


def inventory(trace, coordinates, counts, memory_limit):
    report = geometry(trace.shape, counts)
    require(report["elements"] * REFERENCE_BYTES_PER_CELL <= memory_limit, "独立结构参考估算超过控制器 RSS 上限")
    require(not report["parents_at_or_above_warning_limit"], "几何长宽比达到 MAPDL 默认告警限值")
    mapping = split_hex8(coordinates, counts)
    samples = np.bincount(mapping.parent_index*8+mapping.parent_gauss_index, minlength=8*len(coordinates.element_ids))
    require((samples == prod(counts)//8).all(), "结构子单元未等体积分配所有八个 Gauss 半域")
    report["nodes"] = len(mapping.mesh.node_ids)
    report["independent_memory_estimate_bytes"] = report["elements"] * REFERENCE_BYTES_PER_CELL
    return report, mapping


def solve_layout(trace, mapping, target=None):
    mesh = mapping.mesh
    solver = RectangularReference(mesh)
    results, rows = {}, []
    arrays = {key: getattr(mesh, key) for key in structure.MESH_KEYS} if target else {}
    for n, (event, state) in enumerate(trace.outputs, 1):
        fixed = gauges(mesh) if event["released"] else trace.fixed
        child = structural_transfer.child_state(mapping, state, fixed)
        bbar, strain = structure.previous._measure(solver, child)
        live = child.mechanical_active
        results[event["event_id"]] = measure(mesh, bbar, live)
        stress = bbar.stress_Pa[live]
        global_peak = np.unravel_index(np.argmax(np.abs(stress[:, :, 0])), stress.shape[:2])
        index = np.flatnonzero(live)[global_peak[0]]
        results[event["event_id"]]["peak_abs_Sxx_point"] = {
            "xyz_m": solver.points.xyz_m[index, global_peak[1]].tolist(),
            "stress_Pa": float(stress[global_peak][0]), "material_id": int(mesh.material_ids[index]),
            "parent_element_id": int(mapping.source_mesh.element_ids[mapping.parent_index[index]]),
            "parent_gauss_index": int(mapping.parent_gauss_index[index])+1,
        }
        axes = mesh.axes[live]
        fiber = axes[:, :, 0]
        f, g, h = fiber.T
        sigma = np.einsum("eqj,ej->eq", stress, np.c_[f*f, g*g, h*h, 2*f*g, 2*g*h, 2*f*h])
        results[event["event_id"]]["peak_local_fiber_stress_Pa"] = float(np.abs(sigma).max())
        if not target:
            continue
        full = solver.solve(live, child.fixed, child.compliance_local, strain, formulation="FULL")
        row = {k: event[k] for k in ("event_id", "role", "physical_step", "physical_time_s", "joint_sha256", "released")}
        rows.append(row | {"native_stage": n, "active": live.tolist(),
                            "fixed": {str(k): float(v) for k, v in child.fixed.items()},
                            "comparison": structure.previous.COMPARISON})
        for prefix, data in (("", bbar), ("full_", full)):
            arrays.update({f"{prefix}u_{n}": data.displacement_m, f"{prefix}stress_{n}": data.stress_Pa.mean(axis=1),
                           f"{prefix}elastic_{n}": data.elastic_strain.mean(axis=1), f"{prefix}reaction_{n}": data.reaction_N})
        arrays.update({f"stress_gauss_{n}": bbar.stress_Pa, f"elastic_gauss_{n}": bbar.elastic_strain,
                       f"thermal_strain_{n}": child.thermal_strain, f"chemical_strain_{n}": child.chemical_strain})
        save_lines(target / f"hmdl{n:03}.inp", structure.render_model(mesh, child))
    return results, rows, arrays


def compare(coarse, fine):
    return {event: structure.previous._spatial(data, fine[event]) for event, data in coarse.items()}


def qualify(history, mesh, memory_limit, subdivisions=None):
    """Start with all octants. Refine the most consequential axis and pair all selected events."""
    spans = history.max_gauss_span
    scores = np.zeros(3)
    for name in ("temperature_K", "alpha"):
        values = np.asarray(spans[name])
        scores += values / max(float(values.max()), np.finfo(float).tiny)
    # Thickness is always checked for the bending/release channel. The process
    # gradients select the additional tangential directional comparison.
    axes = (2, int(np.argmax(scores[:2])))
    initial = tuple(subdivisions) if subdivisions else (2, 2, 2)
    if subdivisions is None and geometry(history.shape, initial)["parents_at_or_above_warning_limit"]:
        candidates = sorted(product(LEVELS, repeat=3), key=prod)
        initial = next((choice for choice in candidates
            if len(mesh.element_ids)*prod(choice)*REFERENCE_BYTES_PER_CELL <= memory_limit
            and not geometry(history.shape, choice)["parents_at_or_above_warning_limit"]), None)
        require(initial is not None, "配置资源内未找到满足长宽比的共形 Gauss8 子单元")
    proposals = [initial]
    checked, cached = [], {}

    def sample(counts):
        if counts not in cached:
            shape, mapping = inventory(history, mesh, counts, memory_limit)
            fields, _, _ = solve_layout(history, mapping)
            memory = psutil.Process().memory_info()
            peak = getattr(memory, "peak_wset", memory.rss)
            shape["process_peak_rss_bytes"] = peak
            shape["within_reference_rss_limit"] = peak <= memory_limit
            cached[counts] = shape | {"events": fields}
        return cached[counts]

    for counts in proposals:
        base = sample(counts)
        refined = []
        gaps = []
        withheld = []
        if not base["within_reference_rss_limit"]:
            checked.append({"base": base, "comparisons": [], "spatial_gates": [], "passed": False,
                            "comparison_blockers": [{"reason": "MEASURED_REFERENCE_RSS", "cap_bytes": memory_limit}]})
            break
        for axis in axes:
            expanded = list(counts)
            expanded[axis] *= 2
            if expanded[axis] not in LEVELS:
                withheld.append({"axis": axis, "subdivisions": expanded, "reason": "SUBDIVISION_LIMIT"})
                continue
            estimate = geometry(history.shape, expanded)
            if estimate["parents_at_or_above_warning_limit"]:
                withheld.append({"axis": axis, "reason": "BRICK_ASPECT_RATIO", "geometry": estimate})
                continue
            if estimate["elements"]*REFERENCE_BYTES_PER_CELL > memory_limit:
                withheld.append({"axis": axis, "reason": "INDEPENDENT_REFERENCE_RSS", "geometry": estimate,
                                 "estimated_RSS_bytes": estimate["elements"]*REFERENCE_BYTES_PER_CELL,
                                 "cap_bytes": memory_limit})
                continue
            other = sample(tuple(expanded))
            refined.append(other)
            if not other["within_reference_rss_limit"]:
                withheld.append({"axis": axis, "reason": "MEASURED_REFERENCE_RSS", "cap_bytes": memory_limit,
                                 "peak_bytes": other["process_peak_rss_bytes"]})
                break
            gaps.append(compare(base["events"], other["events"]))
        ok = len(gaps) == len(axes) and all(v["pass"] for gap in gaps for data in gap.values() for v in data.values())
        row = {"base": base, "comparisons": refined, "spatial_gates": gaps, "passed": ok,
               "comparison_blockers": withheld}
        checked.append(row)
        if ok or subdivisions or len(proposals) >= 3 or len(gaps) != len(axes):
            break
        failing = [i for i, gap in enumerate(gaps) if any(not v["pass"] for data in gap.values() for v in data.values())]
        if not failing:
            break
        new = list(counts)
        for i in failing:
            new[axes[i]] *= 2
        if (len(mesh.element_ids)*prod(new)*REFERENCE_BYTES_PER_CELL > memory_limit or geometry(history.shape, new)["parents_at_or_above_warning_limit"]):
            break
        proposals.append(tuple(new))
    return {"cases": checked, "qualified_subdivisions": checked[-1]["base"]["subdivisions"] if checked[-1]["passed"] else None,
            "directional_review_axes": list(axes), "max_directional_gauss_span": spans,
            "brick_aspect_warning_limit": BRICK_ASPECT_WARNING, "scientific_limits": native_structure.SPATIAL_LIMITS,
            "evaluated_history_steps": history.steps_seen, "gel_or_load_formation_groups": history.formation_times}


def compile_events(dataset, target, steps=None, subdivisions=None):
    history = trace(dataset, steps)
    model = dataset.model
    memory_limit = model.resources["controller_rss_bytes"]
    review = qualify(history, model.definition, memory_limit, subdivisions)
    counts = review["qualified_subdivisions"]
    if counts is None:
        latest = review["cases"][-1]
        failures = [(event, field, data) for comparison in latest["spatial_gates"] for event, metrics in comparison.items()
                    for field, data in metrics.items() if not data["pass"]]
        raise ValueError(f"结构发布需要两项独立细化核验。超限项 {failures[:3]}，未完成项 {latest['comparison_blockers']}")
    _, mapping = inventory(history, model.definition, tuple(counts), memory_limit)
    target.mkdir(exist_ok=False, parents=True)
    fields, rows, arrays = solve_layout(history, mapping, target)
    mesh = mapping.mesh
    stages = review["cases"][-1]["spatial_gates"]
    for i, (event, _) in enumerate(history.outputs, 1):
        eid = event["event_id"]
        event.update(native_stage=i, qualification="QUALIFIED_BBAR_SPATIAL_REFERENCE",
                     same_mesh_BBAR_measures=fields[eid], spatial_review=[stage[eid] for stage in stages])
    graph = {"nodes": len(mesh.node_ids), "elements": len(mesh.element_ids), "native_thermal_steps": dataset.count,
             "source_index_sha256": dataset.identity, "thermal_release_sha256": dataset.release_sha,
             "thermal_candidate": str(dataset.candidate), "thermal_evidence": str(dataset.evidence), "mode": history.mode,
             "fixture": history.fixed, "material_library_sha256": history.library.identity,
             "original_release_decision": history.decision, "usable_release_exact_s": str(history.schedule.release_s) if history.schedule.release_s else None,
             "rational_clock": True, "selected_native_events": len(rows), "events": history.graph, "launches": 0}
    master = structure.driver(mesh, [SimpleNamespace(mechanical_active=np.asarray(row["active"]),
               fixed={int(k): v for k, v in row["fixed"].items()}, role=row["role"]) for row in rows]) + ["/EXIT,NOSAVE"]
    structure.audit_commands(master, [(target/f"hmdl{i:03}.inp").read_text("ascii").splitlines() for i in range(1, len(rows)+1)])
    save_lines(target / structure.MASTER, master)
    arrays.update(parent_element_id=model.definition.element_ids[mapping.parent_index],
                  parent_gauss_index=mapping.parent_gauss_index+1,
                  parent_formation_time_s=history.parent_state["formation_time_s"],
                  parent_reference_alpha=history.parent_state["reference_alpha"],
                  parent_reference_temperature_K=history.parent_state["reference_temperature_K"])
    atomic_npz(target / "REFERENCE.npz", **arrays)
    project.write_exclusive(target / structure.GRAPH, graph)
    project.write_exclusive(target / structure.PLAN, {"stages": rows, "study": {"subdivisions": counts,
        "adaptive_spatial_reference": review}})
    return graph
