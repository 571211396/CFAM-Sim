"""Production sparse reference for reaction heat, material tables and radiation."""

from dataclasses import asdict, dataclass
from functools import cached_property
import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_platform_phase4.engine import Coupler, Ledger, ThermalTrial
from ansys_simulation_agent.apdl_platform_phase6.native_model import SURVIVAL
from ansys_simulation_agent.apdl_platform_phase6.thermal import GAUSS8, HEX8
from ansys_simulation_agent.apdl_workbench_v13.production_model import Heat as StableHeat
from ansys_simulation_agent.apdl_workbench_v13.production_model import REFERENCE_LIMIT_J
from ansys_simulation_agent.apdl_workbench_v13.recipe import TOL

from .material_tables import MAX_POINTS


SIGMA = 5.670374419e-8


def exchange_scale(ledger, *, include_surface):
    terms = [ledger.laser_J,ledger.reaction_J,abs(ledger.birth_J)]
    if include_surface:
        terms.append(abs(ledger.convection_J))
    return math.fsum(terms)


class SurfaceCoupler(Coupler):
    """Measure sensible enthalpy through heating and boundary-only cooling."""

    def heat_balance(self, step, trial, applied, chemical):
        increment = Ledger(trial.laser_J,applied,chemical,trial.birth_J,trial.convection_J,trial.storage_increment_J)
        require(increment.laser_J>=0 and all(math.isfinite(v) for v in asdict(increment).values()),
                "联合能量账本包含不合规结果")
        total = step.parent.ledger + increment
        for ledger in (increment,total):
            scale = exchange_scale(ledger,include_surface=True)
            require(abs(ledger.residual_J)<=self.policy.balance_abs_J+self.policy.balance_rel*scale,
                    f"显热焓闭合超限：{ledger.residual_J:.8g} J，输入及边界交换尺度 {scale:.8g} J")
        return increment,total


@dataclass(frozen=True)
class Radiation:
    emissivity: float
    environment_K: float
    grid_K: np.ndarray

    @classmethod
    def parse(cls, settings, thermal_laws, initial):
        raw = settings.get("radiation", {})
        require(isinstance(raw, dict) and set(raw) <= {"enabled","emissivity","environment_K"}
                and type(raw.get("enabled", False)) is bool, "辐射设置格式不正确")
        if not raw.get("enabled"):
            return None
        emissivity, environment = raw["emissivity"], raw["environment_K"]
        require(type(emissivity) in (int,float) and 0 < emissivity <= 1
                and type(environment) in (int,float) and math.isfinite(environment) and environment > 0,
                "启用辐射需要 (0,1] 发射率及正的环境绝对温度")
        lows,highs = zip(*(law.domain for law in thermal_laws.values()), strict=True)
        lower = min(*lows, initial, environment)
        upper = max(*highs, initial, environment)
        # Equal spacing in log(T) provides a bounded pointwise relative error.
        grid = np.geomspace(lower, upper, MAX_POINTS)
        result = cls(float(emissivity), float(environment), grid)
        require(result.max_relative_interpolation_bound() <= 1e-3,
                "辐射有效温区过宽，100 点 HF 表无法满足 0.1% 预定插值误差")
        return result

    def exact(self, t):
        env = self.environment_K
        return self.emissivity*SIGMA*(t + env)*(t*t + env*env)

    @cached_property
    def coefficient(self):
        return self.exact(self.grid_K)

    def interpolate(self, surface_temperature):
        return np.interp(surface_temperature, self.grid_K, self.coefficient)

    def max_relative_interpolation_bound(self):
        lo, hi = self.grid_K[:-1], self.grid_K[1:]
        curvature = self.emissivity*SIGMA*(6*hi + 2*self.environment_K)
        return float(np.max(curvature*(hi-lo)**2/(8*self.exact(lo))))


class ProductionHeat(StableHeat):
    """Keep the sparsity pattern fixed and stream one coupled thermal step."""

    def __init__(self, mesh, laws, ambient, film, layout, radiation):
        super().__init__(mesh,{key:law.base for key,law in laws.items()},ambient,film,layout)
        self.laws = laws
        self.radiation = radiation
        self.variable = any(law.tabulated for law in laws.values())
        self.by_material = {key:np.flatnonzero(mesh.material_ids == key) for key in laws}
        if self.variable:
            self.unit_k = self._directional_stiffness()

    def _directional_stiffness(self):
        basis = 1 + GAUSS8[:,None,:] * HEX8
        natural = np.stack([HEX8[:,axis] * np.delete(basis,axis,axis=-1).prod(axis=-1)/8
                            for axis in range(3)],axis=-1)
        unit = np.empty((len(self.mesh.element_ids),3,8,8))
        for first in range(0,len(unit),2048):
            indices = slice(first,first+2048)
            xyz = self.mesh.node_xyz_m[self.mesh.connectivity[indices]]
            matrix = np.einsum("eid,qik->eqdk", xyz-xyz[:,:1,:], natural)
            physical = np.einsum("qij,eqjd->eqid", natural, np.linalg.inv(matrix))
            local = physical @ self.mesh.axes[indices,None,:,:]
            unit[indices] = np.einsum("eqia,eqja,eq->eaij",local,local,np.linalg.det(matrix))
        return unit

    def energy(self, frame, before, seed, after):
        """Use one common centroid sensible-enthalpy definition at prep and POST."""
        if not self.variable:
            prior,added = self.lump(frame.active & ~frame.born),self.lump(frame.born)
            return float(added@(seed-self.ambient)), float((prior+added)@(after-self.ambient)-prior@(before-self.ambient))
        born, stored = 0., 0.
        for key, group in self.by_material.items():
            law = self.laws[key]
            added = group[frame.born[group]]
            old = group[frame.active[group] & ~frame.born[group]]
            live = group[frame.active[group]]
            conn,v = self.mesh.connectivity, self.mesh.volume_m3
            born += float(v[added]@law.enthalpy(seed[conn[added]].mean(axis=1)))
            stored += float(v[live]@law.enthalpy(after[conn[live]].mean(axis=1)))
            stored -= float(v[old]@law.enthalpy(before[conn[old]].mean(axis=1)))
        return born,stored

    def _matrix_terms(self, frame, temperature):
        if not self.variable:
            return self.capacity,self.k_data
        midpoint = temperature[self.mesh.connectivity].mean(axis=1)
        ce = np.empty_like(midpoint)
        conductivity = np.empty((len(midpoint),3))
        for mid,group in self.by_material.items():
            law = self.laws[mid]
            ce[group] = law.capacity(midpoint[group])
            conductivity[group] = law.conductivities(midpoint[group])
        capacity = np.bincount(self.mesh.connectivity.ravel(), np.repeat(
            frame.active*ce*self.mesh.volume_m3/8,8), minlength=self.n)
        ke = np.einsum("ea,eaij->eij",conductivity,self.unit_k)
        ke *= np.where(frame.active,1.,SURVIVAL)[:,None,None]
        stiffness = np.bincount(self.locations,weights=ke.ravel(),minlength=self.pattern_size)
        return capacity,stiffness

    def time_discrete_storage_J(self, frame, seed, after):
        conn = self.mesh.connectivity
        if not self.variable:
            return float(self.lump(frame.active)@(after-seed))
        result = 0.
        for key,group in self.by_material.items():
            cells = conn[group[frame.active[group]]]
            volume = self.mesh.volume_m3[group[frame.active[group]]]
            centroid = after[cells].mean(axis=1)
            result += float((volume*self.laws[key].capacity(centroid))@(after[cells]-seed[cells]).mean(axis=1))
        return result

    def radiation_faces_for(self, frame):
        exposed = frame.convection_faces
        ids = exposed.ids
        if self.bottom["type"] == "ADIABATIC":
            ids = np.array([i for i in ids if not (
                exposed.book.faces[int(i)].normal[2]<-.5 and
                abs(exposed.book.faces[int(i)].centroid_m[2]-self.z0)<=TOL)],dtype=np.intp)
        return ids

    def prepare(self, frame, before, seed):
        self._update(frame)
        dt = float(frame.right_s-frame.left_s)
        ids = np.fromiter((self.face_book.index[k] for k in frame.heat),dtype=np.intp,count=len(frame.heat))
        power = np.fromiter(frame.heat.values(),dtype=float,count=len(ids))*self.face_book.areas[ids]
        laser = math.fsum(power)
        require(math.isclose(laser,frame.source_audit["P_FE_applied_total_W"],rel_tol=1e-12,abs_tol=1e-12),
                "生产激光离散积分不一致")
        nodal_heat = np.bincount(self.face_book.nodes[ids].ravel(),np.repeat(power/4,4),minlength=self.n)
        rad_ids = self.radiation_faces_for(frame) if self.radiation else np.empty(0,dtype=np.intp)
        rad_nodes = self.face_book.nodes[rad_ids]
        conn = self.mesh.connectivity

        def equation(guess, rate):
            capacity,data = self._matrix_terms(frame,guess)
            radiative = np.zeros(self.n)
            bath = self.bath_load
            if self.radiation:
                hf = self.radiation.interpolate(guess[rad_nodes].mean(axis=1))*self.face_book.areas[rad_ids]/4
                radiative = np.bincount(rad_nodes.ravel(),np.repeat(hf,4),minlength=self.n)
                bath = bath + radiative*(self.radiation.environment_K-self.ambient)
            values = dt*data
            values[self.diagonal] += capacity+dt*(self.film_load+radiative)
            matrix = csr_matrix((values,self.columns,self.indptr),shape=(self.n,self.n))
            rhs = capacity*(seed-self.ambient)+dt*(nodal_heat+bath+rate)
            return matrix,rhs,radiative

        def solve(hgen):
            hgen = np.asarray(hgen,dtype=float)
            require(hgen.shape == frame.active.shape and np.isfinite(hgen).all()
                    and np.all(hgen >= 0) and not hgen[~frame.active].any(), "HGEN 与活动材料状态不一致")
            rate = np.bincount(conn.ravel(), np.repeat(hgen*self.mesh.volume_m3/8,8),minlength=self.n)
            nonlinear = self.variable or self.radiation is not None
            radiative = np.zeros(self.n)
            if nonlinear:
                temperature = seed
                for _ in range(45):
                    matrix,rhs,_ = equation(temperature,rate)
                    rise = splu(matrix.tocsc(),permc_spec="MMD_AT_PLUS_A").solve(rhs)
                    self.factorizations += 1
                    next_temperature = rise+self.ambient
                    if float(np.max(np.abs(next_temperature-temperature))) <= 1e-9:
                        temperature = next_temperature
                        break
                    temperature = .8*next_temperature+.2*temperature
                else:
                    raise ValueError(f"第 {frame.index} 步独立非线性热方程未收敛")
                matrix,rhs,radiative = equation(temperature,rate)
            else:
                matrix,rhs,_ = equation(seed,rate)
                if self.factor_key != dt:
                    self.operator,self.factor = matrix,splu(matrix.tocsc(),permc_spec="MMD_AT_PLUS_A")
                    self.factor_key = dt
                    self.factorizations += 1
                rise = self.factor.solve(rhs)
                temperature = rise+self.ambient
            error = self.last_equation_residual_J = float(np.linalg.norm(matrix@rise-rhs,ord=1))
            require(error <= REFERENCE_LIMIT_J+1e-12*float(np.linalg.norm(rhs,ord=1)),
                    f"第 {frame.index} 步独立离散热方程余项 {error:.8g} J")
            birth,storage = self.energy(frame,before,seed,temperature)
            convection = dt*float(self.film_load@rise-self.bath_load.sum())
            radiant = dt*float(radiative@(temperature-self.radiation.environment_K)) if self.radiation else 0.
            self.last_boundary_energy = {"convection_J":convection,"radiation_J":radiant}
            return ThermalTrial(frame.index,frame.right_s,temperature,hgen,self.mesh.volume_m3,
                                laser*dt,birth,math.fsum((convection,radiant)),storage,
                                "INDEPENDENT_WORKBENCH_INCREMENTAL_HEX8")
        return solve
