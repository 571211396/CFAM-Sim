"""Independent nodal-HF quadrature for four-node SURF152 radiation overlays."""

import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_platform_phase4.engine import ThermalTrial
from ansys_simulation_agent.apdl_platform_phase6.native_model import LIMITS
from ansys_simulation_agent.apdl_workbench_v13.production_model import REFERENCE_LIMIT_J

from . import heat, runtime


METHOD = "SURF152_Q4_NODAL_HF_ROW_SUM_GAUSS2X2"
Q4 = np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])
GAUSS_SHAPE = np.prod(1 + Q4[:,None,:] * Q4[None,:,:] / np.sqrt(3),axis=2) / 4


def film_diagonal(radiation, node_temperature, face_area):
    """Integrate N_i h(T) using the interpolated nodal film coefficients."""
    h_nodes = radiation.interpolate(node_temperature)
    h_gauss = h_nodes @ GAUSS_SHAPE.T
    return (h_gauss @ GAUSS_SHAPE) * (face_area[:,None]/4)


def face_rates(model, frame, temperature, face_area):
    ids,indices,nfilm,nlaser,laser_flux = model.surface_values(frame)
    radiation_ids = model.radiant_ids(frame)
    all_indices = np.r_[indices,radiation_ids]
    node_T = temperature[model.faces.nodes[all_indices]]
    film_ids = indices[:nfilm]
    h,bulk = model.film
    film = h[film_ids]*(node_T[:nfilm].mean(axis=1)-bulk[film_ids])*face_area[:nfilm]
    laser = laser_flux*face_area[nfilm:nfilm+nlaser]
    rad_T = node_T[nfilm+nlaser:]
    rad_weights = film_diagonal(model.radiation,rad_T,face_area[nfilm+nlaser:])
    radiation = np.sum(rad_weights*(rad_T-model.radiation.environment_K),axis=1)
    return np.r_[ids,model.radiant_face_number(radiation_ids)],all_indices,(film,laser,radiation)


class NodalFilmReadback(runtime.BoundaryReadback):
    def surface_integrals(self, monitor, frame, temp):
        model,tag = self.case,self.case.tag(self.step)
        rad = model.radiant_ids(frame)
        if not len(rad):
            return super().surface_integrals(monitor,frame,temp)
        count = len(model.surface_values(frame)[0])+len(rad)
        ids,ids_pin = self.load_vector(monitor,f"sid{tag}.txt",count,"NATIVE_SURF152_IDENTITIES")
        rates,rate_pin = self.load_vector(monitor,f"flux{tag}.txt",count,"NATIVE_SURF152_HFCTOT")
        areas,area_pin = self.load_vector(monitor,f"area{tag}.txt",count,"NATIVE_SURF152_AREA")
        expected,indices,parts = face_rates(model,frame,temp,areas)
        require(np.array_equal(ids,expected) and np.allclose(areas,model.faces.areas[indices],
                rtol=LIMITS["surface_area_relative"],atol=0),"原生对流、激光或辐射表面身份/面积不一致")
        labels = ("convection","laser","radiation")
        measured = np.split(rates,np.cumsum([len(part) for part in parts[:-1]]))
        differences = {}
        for label,value,prediction in zip(labels,measured,parts,strict=True):
            error = differences[label] = float(np.max(np.abs(value-prediction),initial=0.))
            require(np.allclose(value,prediction,rtol=LIMITS["surface_rate_relative"],atol=LIMITS["surface_rate_abs_W"]),
                    f"原生 {label} 与独立面热量不一致，最大差 {error:.7g} W")
        dt = float(frame.right_s-frame.left_s)
        convection,laser,radiation = (math.fsum(values)*dt for values in measured)
        surface = math.fsum((convection,radiation))
        return laser,surface,{"native_heat_rate":rate_pin,"native_area":area_pin,"native_surface_ids":ids_pin,
            "native_max_rate_error_W":max(differences.values()),"native_rate_error_by_field_W":differences,
            "convection_J":convection,"radiation_J":radiation,"surface_loss_J":surface,"surface_reference_method":METHOD}


class NodalFilmHeat(heat.ProductionHeat):
    """Apply the same diagonal film and matching bulk-temperature load to the sparse solve."""

    def prepare(self, frame, before, seed):
        if self.radiation is None:
            return super().prepare(frame,before,seed)
        self._update(frame)
        dt = float(frame.right_s-frame.left_s)
        ids = np.fromiter((self.face_book.index[k] for k in frame.heat),dtype=np.intp,count=len(frame.heat))
        power = np.fromiter(frame.heat.values(),dtype=float,count=len(ids))*self.face_book.areas[ids]
        laser = math.fsum(power)
        require(math.isclose(laser,frame.source_audit["P_FE_applied_total_W"],rel_tol=1e-12,abs_tol=1e-12),
                "生产激光离散积分不一致")
        nodal_heat = np.bincount(self.face_book.nodes[ids].ravel(),np.repeat(power/4,4),minlength=self.n)
        rad_ids = self.radiation_faces_for(frame)
        rad_nodes,rad_areas = self.face_book.nodes[rad_ids],self.face_book.areas[rad_ids]
        conn,environment = self.mesh.connectivity,self.radiation.environment_K

        def equation(guess, rate):
            capacity,data = self._matrix_terms(frame,guess)
            weights = film_diagonal(self.radiation,guess[rad_nodes],rad_areas)
            radiative = np.bincount(rad_nodes.ravel(),weights.ravel(),minlength=self.n)
            values = dt*data
            values[self.diagonal] += capacity+dt*(self.film_load+radiative)
            matrix = csr_matrix((values,self.columns,self.indptr),shape=(self.n,self.n))
            rhs = capacity*(seed-self.ambient)+dt*(nodal_heat+self.bath_load+rate+radiative*(environment-self.ambient))
            return matrix,rhs,radiative

        def solve(hgen):
            hgen = np.asarray(hgen,dtype=float)
            require(hgen.shape==frame.active.shape and np.isfinite(hgen).all()
                    and np.all(hgen>=0) and not hgen[~frame.active].any(),"HGEN 与活动材料状态不一致")
            rate = np.bincount(conn.ravel(),np.repeat(hgen*self.mesh.volume_m3/8,8),minlength=self.n)
            temperature = seed
            for _ in range(45):
                matrix,rhs,_ = equation(temperature,rate)
                rise = splu(matrix.tocsc(),permc_spec="MMD_AT_PLUS_A").solve(rhs)
                self.factorizations += 1
                updated = rise+self.ambient
                if float(np.max(np.abs(updated-temperature)))<=1e-9:
                    temperature = updated
                    break
                temperature = .8*updated+.2*temperature
            else:
                raise ValueError(f"第 {frame.index} 步独立非线性热方程未收敛")
            matrix,rhs,radiative = equation(temperature,rate)
            error = self.last_equation_residual_J = float(np.linalg.norm(matrix@rise-rhs,ord=1))
            require(error<=REFERENCE_LIMIT_J+1e-12*float(np.linalg.norm(rhs,ord=1)),
                    f"第 {frame.index} 步独立离散热方程余项 {error:.8g} J")
            birth,storage = self.energy(frame,before,seed,temperature)
            convection = dt*float(self.film_load@rise-self.bath_load.sum())
            radiant = dt*float(radiative@(temperature-environment))
            self.last_boundary_energy = {"convection_J":convection,"radiation_J":radiant}
            return ThermalTrial(frame.index,frame.right_s,temperature,hgen,self.mesh.volume_m3,
                                laser*dt,birth,math.fsum((convection,radiant)),storage,
                                "INDEPENDENT_WORKBENCH_Q4_NODAL_HF")
        return solve


def bind(model):
    require(model.radiation is not None,"四节点辐射复核要求热学辐射配置")
    model.physics = NodalFilmHeat(model.definition,model.laws,model.initial,model.settings["film_W_m2K"],
                                  model.layout,model.radiation)
    return model


def window(*args):
    from signed_workbench_window import ProcessWindow

    class Window(NodalFilmReadback,ProcessWindow):
        def final_science(self):
            result = super().final_science()
            return result | {"boundary_energy_J":runtime.boundary_totals(self),
                "legacy_convection_ledger_field":"TOTAL_SIGNED_SURFACE_EXCHANGE","surface_reference_method":METHOD}

    return Window(*args)
