"""Vectorised native RST transport for the five signed SOLID185 events."""

import json

import numpy as np

from ansys_simulation_agent.apdl_bpr_r3.worker import result_header
from ansys_simulation_agent.apdl_platform_phase3.history import Mesh, require
from ansys_simulation_agent.apdl_platform_phase5.native import TOLERANCE, compare_apdl
from ansys_simulation_agent.apdl_platform_phase5_followup.coordinate_identity import coordinate_proof
from ansys_simulation_agent.apdl_platform_phase6.solid_reference import recover_gauss

from .structure import MESH_KEYS


def order(ids, expected):
    ids = np.asarray(ids)
    positions = np.argsort(ids)
    require(ids.shape == expected.shape and np.array_equal(ids[positions], expected),
            "RST scope differs from the signed node or element IDs")
    return positions


def bulk_field(field, expected, rows, components):
    positions = order(field.scoping.ids, expected)
    count = len(expected)
    values = np.asarray(field.data)
    pointers = np.asarray(field.data_pointer)
    expected_pointers = np.arange(count) * (rows * components) if rows > 1 else np.empty(0)
    require(values.shape == (count * rows, components) and values.dtype == np.float64
            and np.isfinite(values).all() and np.array_equal(pointers, expected_pointers),
            "RST field is not a complete binary64 nodal or eight-corner block")
    return values.reshape(count, rows, components)[positions]


def bulk_connectivity(geometry, element_ids):
    field = geometry.elements.connectivities_field
    positions = order(field.scoping.ids, element_ids)
    indices = np.asarray(field.data)
    nodes_by_index = np.asarray(geometry.nodes.scoping.ids)
    require(indices.shape == (8 * len(element_ids),) and np.issubdtype(indices.dtype, np.integer)
            and np.array_equal(field.data_pointer, 8 * np.arange(len(element_ids)))
            and np.all((indices >= 0) & (indices < len(nodes_by_index))),
            "RST connectivity is not a complete eight-node block")
    return nodes_by_index[indices.reshape(-1, 8)[positions]]


def check_checkpoint(dpf, server, work, number, paths):
    import audit_structural_rst as reader

    rows = json.loads(paths["plan"].read_bytes())["stages"]
    require(1 <= number <= len(rows) and paths["plan"] == work / "STRUCTURAL_PROBE_PLAN.json",
            "Structural result is outside the signed plan")
    row = rows[number - 1]
    require(row["native_stage"] == number and row["comparison"] == "PHASE6_JOINT_STATE_HISTORY"
            and "beam_reference" not in row, "Unexpected comparison rule or structural stage")
    with np.load(paths["reference"], allow_pickle=False) as archive:
        mesh = Mesh(*(archive[key] for key in MESH_KEYS))
        keys = ("u", "stress", "elastic", "reaction", "stress_gauss", "elastic_gauss")
        reference = {f"{key}_{number}": archive[f"{key}_{number}"] for key in keys}
    active = np.asarray(row["active"], dtype=bool)
    require(active.shape == mesh.element_ids.shape and active.any(), "Invalid signed structural activity")
    nodes = np.unique(mesh.connectivity[active])
    node_ids, element_ids = mesh.node_ids[nodes], mesh.element_ids[active]
    rst = paths["rst"]
    head = result_header(rst)
    require((head["PrecKey"], head["nsets"], head["nnod"], head["nelm"]) == (0, 1, len(node_ids), len(element_ids)),
            "The binary64 RST does not match the signed activity or result set")
    exported, _ = compare_apdl(paths["export"].read_bytes(), mesh, row, reference, number)
    require(not row["released"] or np.abs(exported.reactions).max() <= TOLERANCE["reaction_resultant_N"],
            "A released structural event retains support load")

    geometry, (displacement, stress, elastic, reaction) = reader.open_result(dpf, server, rst)
    order(geometry.nodes.scoping.ids, node_ids)
    order(geometry.elements.scoping.ids, element_ids)
    require(np.array_equal(bulk_connectivity(geometry, element_ids), mesh.node_ids[mesh.connectivity[active]]),
            "RST element topology differs from the signed model")
    xyz = bulk_field(geometry.nodes.coordinates_field, node_ids, 1, 3)[:, 0]
    u = bulk_field(displacement, node_ids, 1, 3)[:, 0]
    fixed = np.array(sorted(map(int, row["fixed"])))
    support_ids = mesh.node_ids[fixed // 3]
    support_nodes = np.unique(support_ids)
    reactions = bulk_field(reaction, support_nodes, 1, 3)[:, 0]
    actual_r = reactions[np.searchsorted(support_nodes, support_ids), fixed % 3]
    expected_r = exported.reactions.ravel()[fixed]
    require(np.array_equal(u, exported.u[nodes]) and np.array_equal(actual_r, expected_r),
            "Direct RST displacement or constrained reactions differ from APDL")
    readback = {"displacement_m": reader.field_error(u, exported.u[nodes]),
                "reaction_N": reader.field_error(actual_r, expected_r),
                "coordinate_readback": coordinate_proof(mesh.node_xyz_m[nodes], xyz)}
    differences = {}
    for name, field, export, base in (("stress_Pa", stress, exported.stress, "stress"),
                                       ("elastic_strain", elastic, exported.elastic, "elastic")):
        corners = bulk_field(field, element_ids, 8, 6)
        readback[name] = reader.verify_mean_export(corners, export[active])
        gauss = recover_gauss(corners)
        expected = reference[f"{base}_gauss_{number}"][active]
        require(gauss.shape == expected.shape and np.isfinite(gauss).all(), "Unexpected native Gauss shape or values")
        differences[name] = float(np.max(np.abs(gauss - expected)))
        require(differences[name] <= TOLERANCE[name], f"Native Gauss {name} differs from independent B-bar")
    readback["same_mesh_BBAR_gauss_max_abs"] = differences
    return {"header": head, "readback": readback}
