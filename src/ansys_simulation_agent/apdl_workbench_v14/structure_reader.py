"""Read a protected structural checkpoint once, keeping only its reference fields."""

import json

import numpy as np

from ansys_simulation_agent.apdl_bpr_r3.worker import result_header
from ansys_simulation_agent.apdl_platform_phase3.history import Mesh, require
from ansys_simulation_agent.apdl_platform_phase5.native import (
    TOLERANCE, compare_apdl, stage_for_apdl,
)
from ansys_simulation_agent.apdl_platform_phase5_followup.coordinate_identity import coordinate_proof
from ansys_simulation_agent.apdl_platform_phase6.solid_reference import recover_gauss

from .structure import MESH_KEYS


def check_checkpoint(dpf, server, work, number, paths):
    """Retain the signed APDL, RST, topology, coordinate and Gauss-point comparisons."""
    import audit_structural_rst as reader

    rows=json.loads(paths["plan"].read_bytes())["stages"]
    require(1<=number<=len(rows) and paths["plan"]==work/"STRUCTURAL_PROBE_PLAN.json",
            "Structural result is outside the signed plan")
    row=rows[number-1]
    require(row["native_stage"]==number and row["comparison"]=="PHASE6_JOINT_STATE_HISTORY"
            and "beam_reference" not in row,"Unexpected comparison rule or physical stage")
    with np.load(paths["reference"],allow_pickle=False) as archive:
        mesh=Mesh(*(archive[key] for key in MESH_KEYS))
        reference={f"{key}_{number}":archive[f"{key}_{number}"] for key in
                   ("u","stress","elastic","reaction","stress_gauss","elastic_gauss")}
    active=np.asarray(row["active"],dtype=bool)
    require(active.shape==mesh.element_ids.shape and active.any(),"Invalid signed structural activity")
    stage=stage_for_apdl(active,{int(k):v for k,v in row["fixed"].items()})
    nodes=np.unique(mesh.connectivity[active])
    node_ids,element_ids=mesh.node_ids[nodes],mesh.element_ids[active]
    rst=paths["rst"]
    head=result_header(rst)
    require((head["PrecKey"],head["nsets"],head["nnod"],head["nelm"])==(0,1,len(node_ids),len(element_ids)),
            "The binary64 RST does not match the active structure or native result-set count")
    exported,_=compare_apdl(paths["export"].read_bytes(),mesh,row,reference,number)
    require(not row["released"] or np.abs(exported.reactions).max()<=TOLERANCE["reaction_resultant_N"],
            "A released structural event retains support load")

    geom,(displacement,stress,elastic,reaction)=reader.open_result(dpf,server,rst)
    fixed=sorted(stage.fixed)
    r_nodes=np.unique(mesh.node_ids[np.asarray(fixed,dtype=int)//3])
    for observed,expected in ((geom.nodes.scoping.ids,node_ids),(geom.elements.scoping.ids,element_ids),
                              (displacement.scoping.ids,node_ids),(stress.scoping.ids,element_ids),
                              (elastic.scoping.ids,element_ids),(reaction.scoping.ids,r_nodes)):
        require(np.array_equal(np.sort(observed),expected),"RST scope differs from the signed node or element IDs")
    links=np.array([geom.elements.element_by_id(int(e)).node_ids for e in element_ids])
    require(np.array_equal(links,mesh.node_ids[mesh.connectivity[active]]),
            "RST node ordering or element connectivity differs from the signed model")
    actual=reader.entity_data(geom.nodes.coordinates_field,node_ids,1,3)[:,0]
    coordinates=coordinate_proof(mesh.node_xyz_m[nodes],actual)
    u=reader.entity_data(displacement,node_ids,1,3)[:,0]
    reactions=dict(zip(reaction.scoping.ids,reaction.data,strict=True))
    actual_r=np.array([reactions[mesh.node_ids[d//3]][d%3] for d in fixed])
    expected_r=exported.reactions.ravel()[fixed]
    require(np.array_equal(u,exported.u[nodes]) and np.array_equal(actual_r,expected_r),
            "Direct RST displacement or constrained reactions differ from the signed APDL export")
    readback={"displacement_m":reader.field_error(u,exported.u[nodes]),
              "reaction_N":reader.field_error(actual_r,expected_r),"coordinate_readback":coordinates}
    differences={}
    for name,field,export,base in (("stress_Pa",stress,exported.stress,"stress"),
                                   ("elastic_strain",elastic,exported.elastic,"elastic")):
        corners=reader.entity_data(field,element_ids,8,6)
        readback[name]=reader.verify_mean_export(corners,export[active])
        gauss=recover_gauss(corners)
        expected=reference[f"{base}_gauss_{number}"][active]
        require(gauss.shape==expected.shape and np.isfinite(gauss).all(),"Unexpected native Gauss shape or values")
        differences[name]=float(np.max(np.abs(gauss-expected)))
        require(differences[name]<=TOLERANCE[name],f"Native Gauss {name} differs from independent B-bar")
    readback["same_mesh_BBAR_gauss_max_abs"]=differences
    return {"header":head,"readback":readback}
