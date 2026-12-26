"""Map rectangular thermal HEX8 parents to conforming structural subcells."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import Mesh, require
from ansys_simulation_agent.apdl_platform_phase3.replay import GAUSS8, HEX8, shape_weights


@dataclass(frozen=True)
class Subcells:
    mesh: Mesh
    parent_index: np.ndarray
    parent_gauss_index: np.ndarray
    source_mesh: Mesh
    node_parent: np.ndarray
    node_shape: np.ndarray

    def sample_points(self, parent_fields):
        """Select the corresponding parent Gauss point for each subcell."""
        require(parent_fields.shape[:2] == (len(self.source_mesh.element_ids), 8),
                "Gauss8 history does not use the parent element and point order")
        return parent_fields[self.parent_index, self.parent_gauss_index]

    def interpolate_nodes(self, field):
        require(field.shape[0] == len(self.source_mesh.node_ids),
                "Nodal field does not identify the parent mesh")
        return np.einsum("ni,ni...->n...", self.node_shape,
                         field[self.source_mesh.connectivity[self.node_parent]])


def split_hex8(source, subdivisions=(2, 2, 2)):
    require(len(subdivisions) == 3 and all(type(n) is int and n >= 1 for n in subdivisions),
            "Use positive integer subdivisions in each Cartesian direction")
    count = np.array(subdivisions)
    corner_increment = (HEX8 > 0).astype(np.int64)
    coordinates, connectivity, ancestry, points, node_parents, monomials = [], [], [], [], [], []
    node_ids = {}
    for parent, conn in enumerate(source.connectivity):
        corners = source.node_xyz_m[conn]
        low, high = corners.min(axis=0), corners.max(axis=0)
        require(np.array_equal(corners, np.where(HEX8 > 0, high, low)),
                "Subcell mapping needs rectangular HEX8 in signed natural-corner order")
        axes = [np.linspace(lo, hi, num+1) for lo, hi, num in zip(low, high, subdivisions, strict=True)]
        for ijk in product(*(range(n) for n in subdivisions)):
            row = []
            for ids in np.array(ijk) + corner_increment:
                xyz = tuple(axis[i] for axis, i in zip(axes, ids, strict=True))
                if xyz not in node_ids:
                    node_ids[xyz] = len(coordinates)
                    coordinates.append(xyz)
                    node_parents.append(parent)
                    monomials.append(2*ids/count-1)
                row.append(node_ids[xyz])
            connectivity.append(row)
            ancestry.append(parent)
            center = 2*(np.asarray(ijk)+.5)/count-1
            points.append(int(np.argmin(np.linalg.norm(GAUSS8-center, axis=1))))
    xyz, conn = np.asarray(coordinates), np.asarray(connectivity)
    parent = np.asarray(ancestry)
    volume = np.prod(np.ptp(xyz[conn], axis=1), axis=1)
    require(np.allclose(np.bincount(parent, weights=volume), source.volume_m3, rtol=2e-14, atol=0.),
            "Refinement changed the sum of child volumes in a parent cell")
    mesh = Mesh(np.arange(1, len(xyz)+1), xyz, np.arange(1, len(conn)+1), conn,
                source.material_ids[parent], source.regions[parent], source.axes[parent],
                volume, source.first_active_step[parent])
    return Subcells(mesh, parent, np.array(points), source,
                    np.array(node_parents), shape_weights(np.asarray(monomials)))
