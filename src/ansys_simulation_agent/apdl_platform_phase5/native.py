"""Small structural probes using the V3.1 SOLID185 emitter and result parser."""

from pathlib import Path
from types import SimpleNamespace
import re

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require
from .material import engineering_constants
from .mechanics import legacy_mechanics


TOLERANCE = {"displacement_m":5e-10, "stress_Pa":250., "elastic_strain":5e-8,
             "reaction_N":1e-4, "reaction_resultant_N":1e-7, "reaction_moment_Nm":1e-10}
ACK_MARKER = "STRUCTURAL_HISTORY_DONE"


def legacy_apdl():
    legacy_mechanics()
    import structural_history_apdl
    return structural_history_apdl


def mesh_for_apdl(mesh):
    return SimpleNamespace(coordinates_m=mesh.node_xyz_m, connectivity=mesh.connectivity,
                           material_axes=mesh.axes, materials=np.arange(len(mesh.element_ids)),
                           count=len(mesh.element_ids))


def stage_for_apdl(live, fixed, role="endpoint"):
    return SimpleNamespace(active=live, fixed=fixed, role=role, scale=np.ones(len(live)), expected=None)


def render_model(mesh, response):
    """Uniform element constants/eigenstrain only, as supported by this native contract."""
    apdl = legacy_apdl()
    solid = mesh_for_apdl(mesh)
    stage = stage_for_apdl(response.mechanical_active, response.fixed)
    eigen = response.reference_strain + (response.thermal_strain + response.chemical_strain)
    cards = {}
    for e in np.flatnonzero(stage.active):
        compliance = response.compliance_local[e]
        require(np.allclose(compliance, compliance[0], rtol=5e-14, atol=1e-29)
                and np.allclose(eigen[e], eigen[e,0], rtol=0, atol=1e-14),
                "Native probe requires uniform within-element stiffness and eigenstrain")
        values = engineering_constants(compliance[0])
        cards[e] = SimpleNamespace(elastic=SimpleNamespace(E_Pa=values[:3], nu_xy_yz_xz=values[3:6], G_Pa=values[6:]))
    return apdl.render_model(solid, cards, stage, np.repeat(eigen[:,0:1], 8, axis=1))


def driver(mesh, responses):
    labels = {"BEFORE_RELEASE":"before_release", "AFTER_RELEASE":"after_release"}
    apdl = legacy_apdl()
    body = apdl.render_driver(mesh_for_apdl(mesh),
                              [stage_for_apdl(r.mechanical_active,r.fixed,labels.get(r.role,r.role)) for r in responses])
    output = []
    for line in body:
        # Save a DB at every verified stage, as well as retaining each native RST.
        if line.startswith("*CFOPEN,hpost") and output[-2:] != ["FINISH","SAVE"]:
            require(output[-1] == "FINISH", "Unexpected V3.1 export closure")
            output.append("SAVE")
        output.append(line)
        if line == "/CLEAR,NOSTART":
            output.append("/CONFIG,RESUPREC,0")
    return output


def audit_commands(master, models):
    require(master.count("SOLVE") == len(models) and master.count("SAVE") == len(models)
            and [line for line in master if re.fullmatch(r"/INPUT,hmdl\d{3},inp", line)]
            == [f"/INPUT,hmdl{i:03},inp" for i in range(1,len(models)+1)]
            and all("*GET,HSCOUNT,ACTIVE,0,SET,NSET" in master and f"('HPOST{i:03}')" in master
                    for i in range(1,len(models)+1)), "Structural driver is not the exact bounded stage graph")
    for model in models:
        require(all(not re.match(r"(?:SOLVE\b|/SYS\b|/INPUT\b|RESUME\b|BFE\b|BF\b|MP,ALP|MP,CTE|/EXIT)", line)
                    for line in model)
                and model.count("INISTATE,SET,DTYP,EPEL") == 1 and model.count("NLGEOM,OFF") == 1,
                "Unexpected state, nonlinear command or duplicate thermal load in a structural deck")


def compare_apdl(raw, mesh, row, reference, number):
    stage = stage_for_apdl(np.array(row["active"],dtype=bool), {int(k):v for k,v in row["fixed"].items()})
    result = legacy_apdl().readback(raw, mesh_for_apdl(mesh), stage)
    nodal = np.unique(mesh.connectivity[stage.active])
    fixed = sorted(stage.fixed)
    u_ref = reference[f"u_{number}"]
    s_ref = reference[f"stress_{number}"]
    eps_ref = reference[f"elastic_{number}"]
    r_ref = reference[f"reaction_{number}"]
    residual = {
        "displacement_m": float(np.max(np.abs(result.u[nodal]-u_ref[nodal]))),
        "stress_Pa":float(np.max(np.abs(result.stress[stage.active]-s_ref[stage.active]))),
        "elastic_strain":float(np.max(np.abs(result.elastic[stage.active]-eps_ref[stage.active]))),
        "reaction_N":float(np.max(np.abs(result.reactions.ravel()[fixed]-r_ref.ravel()[fixed]))),
        "reaction_resultant_N":float(np.max(np.abs(result.reactions.sum(axis=0)))),
        "reaction_moment_Nm":float(np.max(np.abs(np.cross(mesh.node_xyz_m,result.reactions).sum(axis=0)))),
    }
    require(all(value <= TOLERANCE[key] for key,value in residual.items()),
            f"Native structural stage does not satisfy predeclared comparisons: {residual}")
    return result, residual


def decode_inputs(root):
    from ansys_simulation_agent.apdl_platform_phase3.history import Mesh
    from ansys_simulation_agent.apdl_platform_smp.evidence import read_json

    rows = read_json(root/"STRUCTURAL_PROBE_PLAN.json")["stages"]
    with np.load(Path(root)/"REFERENCE.npz",allow_pickle=False) as f:
        reference = {name:f[name] for name in f.files}
    names = ("node_ids","node_xyz_m","element_ids","connectivity","material_ids","regions","axes","volume_m3","first_active_step")
    return Mesh(*(reference[x] for x in names)), rows, reference
