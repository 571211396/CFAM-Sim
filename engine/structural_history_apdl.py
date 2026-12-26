"""SOLID185 initial-strain input and native result-set identity readback."""
from dataclasses import dataclass

import numpy as np

import paths_local
from science_v12 import local_angles, marker, wait_gate
from structural_history_plan import present_nodes


DOFS = ("UX", "UY", "UZ")
COMPONENTS = ("X", "Y", "Z", "XY", "YZ", "XZ")
TERMINAL = "STRUCTURAL_HISTORY_DONE"


def number(value):
    if not np.isfinite(value):
        raise ValueError("Nonfinite APDL input")
    return f"{float(value):.17g}"


def csv(values):
    return ",".join(number(x) for x in values)


def ids(mesh, stage):
    return np.flatnonzero(present_nodes(mesh, stage.active)), np.flatnonzero(stage.active)


def stage_load(mesh, stage, previous, corners):
    reference = np.zeros_like(stage.thermal)
    for e in np.flatnonzero(stage.active):
        origin = int(stage.reference_stage[e])
        if origin:
            old = previous[origin][mesh.connectivity[e]]
            if not np.isfinite(old).all():
                raise ValueError("Missing verified birth-displacement node")
            reference[e] = corners[e] @ old.ravel()
    return stage.thermal + stage.chemical + reference, reference


def render_model(mesh, cards, stage, eigenstrain):
    nodes, elements = ids(mesh, stage)
    body = ["/PREP7", "/UNITS,SI", "ET,1,185", "KEYOPT,1,2,0", "KEYOPT,1,3,0", "CSYS,0"]
    for n in nodes:
        body.append(f"N,{n+1},{csv(mesh.coordinates_m[n])}")
    mats, axes_ids = {}, {}
    for e in elements:
        material, scale = mesh.materials[e], float(stage.scale[e])
        key = material, scale
        if key not in mats:
            mid = mats[key] = len(mats) + 1
            elastic = cards[material].elastic
            vals = np.r_[elastic.E_Pa*scale, elastic.nu_xy_yz_xz, elastic.G_Pa*scale]
            labels = ("EX", "EY", "EZ", "PRXY", "PRYZ", "PRXZ", "GXY", "GYZ", "GXZ")
            body.extend(f"MP,{label},{mid},{number(value)}" for label, value in zip(labels, vals, strict=True))
        axes = mesh.material_axes[e]
        orientation = tuple(axes.ravel())
        if orientation not in axes_ids:
            cid = axes_ids[orientation] = 11 + len(axes_ids)
            body.extend(("CSYS,0", f"LOCAL,{cid},CART,0,0,0,{csv(local_angles(axes))}"))
        body.extend(("CSYS,0", "TYPE,1", f"MAT,{mats[key]}", f"ESYS,{axes_ids[orientation]}",
                     "EN," + ",".join(str(int(x)) for x in (e+1, *(mesh.connectivity[e]+1)))))
    body.extend(("ESYS,0", "INISTATE,SET,CSYS,0", "INISTATE,SET,NODE,1", "INISTATE,SET,DTYP,EPEL"))
    for e in elements:
        for n, strain in zip(mesh.connectivity[e], eigenstrain[e], strict=True):
            body.append(f"INISTATE,DEFINE,{n+1},{e+1},,,{csv(-strain)}")
    body.extend(("ALLSEL,ALL", "FINISH", "/SOLU", "ANTYPE,STATIC,NEW", "NLGEOM,OFF", "NROPT,FULL",
                 "EQSLV,SPARSE", "AUTOTS,OFF", "NSUBST,1,1,1", "KBC,1", "TIME,1", "OUTRES,ALL,ALL"))
    body.extend(f"D,{d//3+1},{DOFS[d%3]},{number(value)}" for d, value in sorted(stage.fixed.items()))
    return body


def write_record(*parameters):
    return ["*VLEN,1", "*VWRITE," + ",".join(map(str, parameters)), f"({len(parameters)}E26.17E3)"]


def render_driver(mesh, stages):
    body = []
    for i, stage in enumerate(stages, 1):
        tag = f"{i:03}"
        nodes, elements = ids(mesh, stage)
        body.extend(("FINISH", "/CLEAR,NOSTART", f"/FILNAME,hist{tag},0"))
        body.extend(marker(f"hpre{tag}", f"HPRE{tag}"))
        body.extend(wait_gate(f"gpre{tag}"))
        body.extend((f"/INPUT,hmdl{tag},inp", f"/COM,REAL_HISTORY_SOLVE_{tag}", "SOLVE", "FINISH",
                     "/POST1", f"FILE,hist{tag},rst", "SET,LAST", "RSYS,0"))
        for key, item in (("HSCOUNT", "NSET"), ("HSLOAD", "LSTP"), ("HSSUB", "SBST"), ("HSTIME", "TIME")):
            body.append(f"*GET,{key},ACTIVE,0,SET,{item}")
        entries = [(f"HS{k}", "S", c) for k, c in enumerate(COMPONENTS, 1)]
        entries += [(f"HE{k}", "EPEL", c) for k, c in enumerate(COMPONENTS, 1)]
        body.extend(f"ETABLE,{label},{quantity},{component},AVG" for label, quantity, component in entries)
        body.append(f"*CFOPEN,hs{tag},txt")
        body.extend(write_record("HSCOUNT", "HSLOAD", "HSSUB", "HSTIME"))
        for n in nodes:
            body.extend(f"*GET,HU{k},NODE,{n+1},U,{c}" for k, c in enumerate(COMPONENTS[:3], 1))
            body.extend(write_record(n+1, "HU1", "HU2", "HU3"))
        for e in elements:
            for prefix in ("HS", "HE"):
                body.extend(f"*GET,HV{k},ELEM,{e+1},ETAB,{prefix}{k}" for k in range(1, 7))
                body.extend(write_record(e+1, "HV1", "HV2", "HV3"))
                body.extend(write_record(e+1, "HV4", "HV5", "HV6"))
        for d in sorted(stage.fixed):
            body.append(f"*GET,HRF,NODE,{d//3+1},RF,F{COMPONENTS[d%3]}")
            body.extend(write_record(d//3+1, d%3+1, "HRF", 0))
        body.extend(("*CFCLOS", "FINISH"))
        if i == len(stages) or stage.role in ("before_release", "after_release"):
            body.append("SAVE")
        body.extend(marker(f"hpost{tag}", f"HPOST{tag}"))
        body.extend(wait_gate(f"gpost{tag}"))
    return body + marker("batch_done", TERMINAL)


@dataclass
class Fields:
    u: np.ndarray
    stress: np.ndarray
    elastic: np.ndarray
    reactions: np.ndarray


def readback(raw, mesh, stage):
    nodes, elements = ids(mesh, stage)
    fixed = sorted(stage.fixed)
    data = np.array([[float(x) for x in line.split()] for line in raw.decode("ascii").splitlines() if line.strip()])
    if data.shape != (1+len(nodes)+4*len(elements)+len(fixed), 4) or not np.isfinite(data).all():
        raise ValueError("STRUCTURAL_HISTORY_RESULT_SIZE_OR_VALUE")
    # A wrong or absent RST set stays a hard failure. CNVG is not used to
    # infer the state of a completed static linear load step.
    if not np.array_equal(data[0], [1., 1., 1., 1.]):
        raise ValueError("STRUCTURAL_HISTORY_RESULT_SET_MISMATCH")
    start = 1+len(nodes)
    nodal = data[1:start]
    elemental = data[start:start+4*len(elements)].reshape(len(elements), 4, 4)
    reactions = data[start+4*len(elements):]
    if (not np.array_equal(nodal[:, 0], nodes+1)
            or not np.array_equal(elemental[:, :, 0], np.repeat((elements+1)[:, None], 4, axis=1))
            or not np.array_equal(reactions[:, :2], [(d//3+1, d%3+1) for d in fixed])
            or np.any(reactions[:, 3] != 0.)):
        raise ValueError("STRUCTURAL_HISTORY_NATIVE_FIELD_IDENTITY")
    u = np.full(mesh.coordinates_m.shape, np.nan)
    u[nodes] = nodal[:, 1:]
    stress = np.full((mesh.count, 6), np.nan)
    elastic = np.full_like(stress, np.nan)
    stress[elements] = elemental[:, :2, 1:].reshape(len(elements), 6)
    elastic[elements] = elemental[:, 2:, 1:].reshape(len(elements), 6)
    r = np.zeros(mesh.coordinates_m.shape)
    r.ravel()[fixed] = reactions[:, 2]
    if stage.expected:
        du = float(np.max(np.abs(u[nodes]-stage.expected["u"])))
        ds = float(np.max(np.abs(stress[elements]-stage.expected["s"])))
        if du > 5e-10 or ds > 250.:
            raise RuntimeError(f"STRUCTURAL_HISTORY_INISTATE_PROBE_FAIL {stage.role} {du:g} m {ds:g} Pa")
    if np.max(np.abs(u.ravel()[fixed]-[stage.fixed[d] for d in fixed])) > 5e-10:
        raise RuntimeError("STRUCTURAL_HISTORY_CONSTRAINT_MISMATCH")
    return Fields(u, stress, elastic, r)
