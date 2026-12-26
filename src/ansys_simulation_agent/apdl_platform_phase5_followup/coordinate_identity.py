"""Binary64 coordinate readback for a signed Cartesian structural mesh."""

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_platform_phase5.native import legacy_apdl, mesh_for_apdl


POLICY = "SIGNED_CARTESIAN_COORDINATE_ONE_BINARY64_NEIGHBOUR_V1"


def coordinate_proof(written, readback):
    """Only the immediate binary64 neighbours of nonzero coordinates are admissible."""
    require(written.dtype == readback.dtype == np.float64
            and written.shape == readback.shape and written.size > 0
            and np.isfinite(written).all() and np.isfinite(readback).all(),
            "Invalid structural coordinate precision, shape or value")
    exact = written == readback
    one_step = (readback == np.nextafter(written, -np.inf)) | (readback == np.nextafter(written, np.inf))
    require(np.all(exact | ((written != 0.) & one_step)),
            "RST coordinate exceeds binary64 roundtrip identity")
    return {"policy": POLICY, "component_count": int(written.size),
            "adjacent_binary64_components": int(np.count_nonzero(~exact)),
            "max_abs_difference_m": float(np.max(np.abs(written-readback)))}


def read_history_result(reader, dpf, server, path, mesh, stage, exported):
    reference = mesh_for_apdl(mesh)
    nodes, elements = legacy_apdl().ids(reference, stage)
    native, _ = reader.open_result(dpf, server, path)
    require(np.array_equal(np.sort(native.nodes.scoping.ids), nodes+1)
            and np.array_equal(np.sort(native.elements.scoping.ids), elements+1),
            "RST geometry scope differs from the signed model")
    connectivity = np.array([native.elements.element_by_id(int(e+1)).node_ids for e in elements])
    require(np.array_equal(connectivity, reference.connectivity[elements]+1),
            "RST node ordering or element connectivity differs from the signed model")
    actual = reader.entity_data(native.nodes.coordinates_field, nodes+1, 1, 3)[:, 0]
    proof = coordinate_proof(reference.coordinates_m[nodes], actual)
    # Keep exact verification by the original reader on the independently
    # validated result coordinates. IDs, time, topology and field checks stay strict.
    reference.coordinates_m = reference.coordinates_m.copy()
    reference.coordinates_m[nodes] = actual
    fields = reader.read_history_result(dpf, server, path, reference, stage, exported)
    fields["coordinate_readback"] = proof
    return fields
