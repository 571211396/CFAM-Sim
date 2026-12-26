"""Independent HEX8 references for the native elastic structure channel."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_platform_phase3.replay import GAUSS8, HEX8, Projection
from ansys_simulation_agent.apdl_platform_phase5.material import strain_transform
from ansys_simulation_agent.apdl_platform_phase5.mechanics import legacy_mechanics


@dataclass(frozen=True)
class ElasticFields:
    displacement_m: np.ndarray
    stress_Pa: np.ndarray
    elastic_strain: np.ndarray
    reaction_N: np.ndarray
    max_free_residual_N: float
    energy_J: float


class Hex8Reference:
    """Same geometry and constitutive law under full and B-bar integration."""

    def __init__(self, mesh):
        self.mesh = mesh
        self.points = Projection(mesh, "gauss8")
        brick = legacy_mechanics().brick
        self.gradient = np.array([[brick(q, mesh.node_xyz_m[conn])[1] for q in GAUSS8]
                                  for conn in mesh.connectivity])
        volume_trace = self.gradient[:, :, :3, :].sum(axis=2)
        integrated = np.einsum("eq,eqj->ej", self.points.volume_m3, volume_trace)
        mean = integrated / mesh.volume_m3[:, None]
        self.bbar = self.gradient.copy()
        self.bbar[:, :, :3, :] += (mean[:, None, :] - volume_trace)[:, :, None, :] / 3.
        self.transform = np.stack([strain_transform(axis) for axis in mesh.axes])
        self.dofs = (mesh.connectivity[..., None]*3 + np.arange(3)).reshape(-1, 24)

    def solve(self, live, fixed, compliance_local, eigenstrain, *, formulation):
        require(formulation in {"BBAR", "FULL"}, "Undefined structural integration")
        mesh = self.mesh
        require(live.dtype == bool and live.shape == mesh.element_ids.shape and live.any(),
                "The reference requires a nonempty active structure")
        el = np.flatnonzero(live)
        B = (self.bbar if formulation == "BBAR" else self.gradient)[el]
        D = self.transform[el]
        W = self.points.volume_m3[el]
        require(compliance_local.shape == (len(live), 8, 6, 6) and eigenstrain.shape == (len(live), 8, 6)
                and np.isfinite(compliance_local[el]).all() and np.isfinite(eigenstrain[el]).all(),
                "Non-finite or incomplete quadrature constitutive state")
        C = np.einsum("eri,eqrs,esj->eqij", D, np.linalg.inv(compliance_local[el]), D)
        eigen = eigenstrain[el]
        stiffness = np.einsum("eqci,eqcd,eqdj,eq->eij", B, C, B, W, optimize=True)
        equivalent = np.einsum("eqci,eqcd,eqd,eq->ei", B, C, eigen, W, optimize=True)
        n = mesh.node_xyz_m.size
        dofs = self.dofs[el]
        K = coo_matrix((stiffness.ravel(), (np.repeat(dofs, 24, axis=1).ravel(),
                                            np.tile(dofs, (1, 24)).ravel())), shape=(n, n)).tocsc()
        f = np.zeros(n)
        np.add.at(f, dofs.ravel(), equivalent.ravel())
        u = np.zeros(n)
        constrained = np.array(sorted(fixed), dtype=np.int64)
        present = np.unique(dofs)
        require(np.isin(constrained, present).all(), "A constraint points outside the active mesh")
        u[constrained] = [fixed[i] for i in constrained]
        free = np.setdiff1d(present, constrained)
        if free.size:
            u[free] = spsolve(K[free, :][:, free], (f-K@u)[free])
        residual = K@u-f
        maximum = float(np.max(np.abs(residual[free]), initial=0.))
        require(np.isfinite(u).all() and maximum <= max(1e-9, 1e-8*float(np.abs(f).max())),
                "Independent structural force equilibrium failed")
        strain = np.full_like(eigenstrain, np.nan)
        stress = np.full_like(eigenstrain, np.nan)
        strain[el] = np.einsum("eqcj,ej->eqc", B, u[dofs]) - eigen
        stress[el] = np.einsum("eqij,eqj->eqi", C, strain[el])
        energy = float(.5*np.einsum("eqc,eqc,eq->", stress[el], strain[el], W))
        r = np.zeros(n)
        r[constrained] = residual[constrained]
        return ElasticFields(u.reshape(-1, 3), stress, strain, r.reshape(-1, 3), maximum, energy)


def recover_gauss(corners):
    """Interpolate the native element's own ordered nodal values at 2×2×2 points."""
    from ansys_simulation_agent.apdl_platform_phase3.replay import shape_weights
    return np.einsum("qi,ei...->eq...", shape_weights(GAUSS8), corners)


def check_gauss_recovery():
    # Eight coefficients give a general trilinear stress polynomial.
    def evaluate(xyz):
        x, y, z = xyz.T
        return 3. - 2*x + 5*y + 7*z - 4*x*y + 9*y*z - 8*z*x + 11*x*y*z

    expected = evaluate(GAUSS8)
    actual = recover_gauss(evaluate(HEX8)[None])[0]
    difference = float(np.abs(expected-actual).max())
    require(difference <= 64 * np.finfo(float).eps * np.abs(expected).max(),
            "The ordered RST eight-corner interpolation failed trilinear reproduction")
    return difference
