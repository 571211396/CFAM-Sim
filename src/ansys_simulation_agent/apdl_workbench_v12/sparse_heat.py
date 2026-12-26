"""Sparse counterpart of the validated constant-property discrete reference."""

import math

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_platform_phase4.engine import ThermalTrial
from ansys_simulation_agent.apdl_platform_phase6.native_model import SURVIVAL
from ansys_simulation_agent.apdl_platform_phase6.thermal import GAUSS8, HEX8, OfflineHeat


class SparseHeat(OfflineHeat):
    """Same Gauss8, lumped Cp/film, backward Euler and dead stiffness in CSC."""

    def __init__(self, mesh, materials, ambient_K, film_W_m2K):
        self.mesh, self.ambient, self.film = mesh, float(ambient_K), float(film_W_m2K)
        cards = [materials[int(i)] for i in mesh.material_ids]
        self.birth_K = np.array([c.birth_K for c in cards])
        self.capacity_by_corner = np.array([c.density * c.heat_capacity for c in cards]) * mesh.volume_m3 / 8
        basis = 1 + GAUSS8[:, None, :] * HEX8
        natural = np.stack([HEX8[:, i] * np.delete(basis, i, axis=-1).prod(axis=-1) / 8 for i in range(3)], axis=-1)
        conn = mesh.connectivity
        # Shift each cell to its own origin before computing gradients.
        xyz = mesh.node_xyz_m[conn]
        xyz = xyz - xyz[:, :1, :]
        jacobian = np.einsum("eid,qik->eqdk", xyz, natural)
        weights = np.linalg.det(jacobian)
        require(np.all(weights > 0) and np.allclose(weights.sum(axis=1), mesh.volume_m3, rtol=1e-10, atol=0),
                "Sparse thermal integration found an invalid HEX8 volume")
        grad = np.einsum("qij,eqjd->eqid", natural, np.linalg.inv(jacobian))
        k = mesh.axes @ np.array([np.diag(c.conductivity_W_mK) for c in cards]) @ mesh.axes.transpose(0, 2, 1)
        self.ke = np.einsum("eqid,edb,eqjb,eq->eij", grad, k, grad, weights)
        require(np.allclose(self.ke.sum(axis=2), 0, rtol=0, atol=1e-12), "Sparse element stiffness does not conserve heat")
        self.rows = np.repeat(conn, 8, axis=1).ravel()
        self.cols = np.tile(conn, (1, 8)).ravel()

    def prepare(self, frame, before, seed):
        dt = float(frame.right_s - frame.left_s)
        capacity = self.lump(frame.active)
        old = self.lump(frame.active & ~frame.born)
        film, surface = np.zeros_like(capacity), np.zeros_like(capacity)
        powers = []
        for face in frame.convection_faces:
            ids = np.asarray(face.node_ids) - 1
            power = face.area_m2 * frame.heat.get((face.element_id, face.face_number), 0.)
            film[ids] += self.film * face.area_m2 / 4
            surface[ids] += power / 4
            powers.append(power)
        laser = math.fsum(powers)
        require(math.isclose(laser, frame.source_audit["P_FE_applied_total_W"], abs_tol=1e-12, rel_tol=1e-12),
                "Sparse surface quadrature differs from the mapped power")
        coefficients = self.ke * (dt * np.where(frame.active, 1., SURVIVAL))[:, None, None]
        size = len(capacity)
        matrix = coo_matrix((coefficients.ravel(), (self.rows, self.cols)), shape=(size, size)).tocsc()
        factor = splu(matrix + diags(capacity + dt * film, format="csc"))
        rhs = capacity * (seed - self.ambient) + dt * surface
        prior = float(np.dot(old, before - self.ambient))
        birth = float(np.dot(capacity - old, seed - self.ambient))

        def solve(hgen):
            rates = np.zeros_like(capacity)
            hgen = np.asarray(hgen)
            require(hgen.shape == frame.active.shape and np.isfinite(hgen).all()
                    and (hgen >= 0).all() and not hgen[~frame.active].any(), "Activity and reaction heat do not agree")
            np.add.at(rates, self.mesh.connectivity.ravel(), np.repeat(hgen * self.mesh.volume_m3 / 8, 8))
            rise = factor.solve(rhs + dt * rates)
            return ThermalTrial(frame.index, frame.right_s, self.ambient + rise, hgen, self.mesh.volume_m3,
                                laser * dt, birth, dt * float(np.dot(film, rise)),
                                float(np.dot(capacity, rise)) - prior, "INDEPENDENT_SPARSE_HEX8_BACKWARD_EULER")

        return solve
