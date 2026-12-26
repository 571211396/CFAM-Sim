"""Extend the guarded native window with a separately measured radiative balance."""

from dataclasses import asdict
import math

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_platform_phase6.native_model import LIMITS
from ansys_simulation_agent.apdl_workbench_v13.production_runtime import SurfaceReadback


class BoundaryReadback(SurfaceReadback):
    def discrete_balance(self, frame, temperature, laser, surface_loss, hgen, volume):
        storage = self.case.physics.time_discrete_storage_J(frame,self.seed,temperature)
        hgen_J = float(np.dot(hgen,volume))*float(frame.right_s-frame.left_s)
        residual = math.fsum((laser,hgen_J,-surface_loss,-storage))
        scale = math.fsum((laser,hgen_J,abs(surface_loss),abs(storage)))
        require(abs(residual)<=LIMITS["energy_abs_floor_J"]+LIMITS["cumulative_enthalpy_relative"]*scale,
                f"实测原生热量和离散热方程储热不闭合：{residual:.8g} J")
        return {"endpoint_capacity_delta_J":storage,"discrete_residual_J":residual,"discrete_scale_J":scale}

    def surface_integrals(self, monitor, frame, temp):
        model,tag = self.case,self.case.tag(self.step)
        rad = model.radiant_ids(frame)
        if not len(rad):
            laser,conv,detail = super().surface_integrals(monitor,frame,temp)
            return laser,conv,detail | {"convection_J":conv,"radiation_J":0.,"surface_loss_J":conv}
        expected,indices,nfilm,nlaser,flux = model.surface_values(frame)
        ids_expected = np.r_[expected,model.radiant_face_number(rad)]
        count = len(ids_expected)
        ids,ids_pin = self.load_vector(monitor,f"sid{tag}.txt",count,"NATIVE_SURF152_IDENTITIES")
        rates,rate_pin = self.load_vector(monitor,f"flux{tag}.txt",count,"NATIVE_SURF152_HFCTOT")
        areas,area_pin = self.load_vector(monitor,f"area{tag}.txt",count,"NATIVE_SURF152_AREA")
        face_indices = np.r_[indices,rad]
        physical_areas = model.faces.areas[face_indices]
        require(np.array_equal(ids,ids_expected) and np.allclose(areas,physical_areas,
                rtol=LIMITS["surface_area_relative"],atol=0),"原生对流、激光或辐射表面身份/面积不一致")
        face_T = temp[model.faces.nodes[face_indices]].mean(axis=1)
        h,bulk = model.film
        T_env = model.radiation.environment_K
        conv = h[indices[:nfilm]]*(face_T[:nfilm]-bulk[indices[:nfilm]])
        rad_T = face_T[nfilm+nlaser:]
        radiation = model.radiation.interpolate(rad_T)*(rad_T-T_env)
        signed_expected = np.r_[conv,flux,radiation]*physical_areas
        error = float(np.max(np.abs(rates-signed_expected),initial=0.))
        require(np.allclose(rates,signed_expected,rtol=LIMITS["surface_rate_relative"],atol=LIMITS["surface_rate_abs_W"]),
                f"原生辐射/对流/激光率与独立面热量不一致，最大差 {error:.7g} W")
        dt = float(frame.right_s-frame.left_s)
        convection,laser,radiation = (math.fsum(values)*dt for values in
            (rates[:nfilm],rates[nfilm:nfilm+nlaser],rates[nfilm+nlaser:]))
        surface = math.fsum((convection,radiation))
        return laser,surface,{"native_heat_rate":rate_pin,"native_area":area_pin,"native_surface_ids":ids_pin,
            "native_max_rate_error_W":error,"convection_J":convection,"radiation_J":radiation,"surface_loss_J":surface}


def boundary_totals(window):
    values = {key:math.fsum(row["native_surfaces"].get(key,0.) for row in window.receipts)
              for key in ("convection_J","radiation_J","surface_loss_J")}
    total = asdict(window.joint.ledger)
    require(math.isclose(values["surface_loss_J"],total["convection_J"],rel_tol=1e-8,abs_tol=1e-12),
            "分项边界热量与正式累计能量不一致")
    return values


def window(*args):
    from signed_workbench_window import ProcessWindow

    class Window(BoundaryReadback,ProcessWindow):
        def final_science(self):
            result = super().final_science()
            return result | {"boundary_energy_J":boundary_totals(self),"legacy_convection_ledger_field":"TOTAL_SIGNED_SURFACE_EXCHANGE"}

    return Window(*args)
