"""Vertical projected Gaussian on highest active structured-column surfaces.

Scope: conforming axis-aligned StructuredThermalBlock. No oblique rays, shadow
optics, beam focusing, absorption changes or power renormalization are implied.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.integrate import quad
from ansys_simulation_agent.deposition.surface import upward_exposed_faces

TOPMOST = "TOPMOST_EXPOSED_ACTIVE_SURFACE"
LEGACY_CONTROL = "LEGACY_TARGET_Z_AREA_INTEGRATED_CONTROL_ONLY"


def topmost_active_faces(mesh, active_ids):
    """One highest active upward face per common structured XY column.

    Using mesh-axis indices as geometry keys also handles disconnected active
    levels: an exposed lower face under an active upper body is still hidden.
    Runtime element handles are returned for loading, never used as selectors.
    """
    highest = {}
    for face in upward_exposed_faces(mesh, active_ids):
        points = mesh.node_coordinates_m[np.asarray(face.node_ids)-1]
        lo, hi = points.min(axis=0), points.max(axis=0)
        if not math.isclose(lo[2], hi[2], rel_tol=0, abs_tol=1e-12):
            raise ValueError("VERTICAL_MAPPING_REQUIRES_HORIZONTAL_RECTANGULAR_FACES")
        ix = int(np.searchsorted(mesh.x_coordinates_m, face.centroid_m[0])-1)
        iy = int(np.searchsorted(mesh.y_coordinates_m, face.centroid_m[1])-1)
        expected = (mesh.x_coordinates_m[ix], mesh.x_coordinates_m[ix+1],
                    mesh.y_coordinates_m[iy], mesh.y_coordinates_m[iy+1])
        if not np.allclose([lo[0], hi[0], lo[1], hi[1]], expected, rtol=0, atol=1e-12):
            raise ValueError("NONCONFORMING_PROJECTED_FACE_UNSUPPORTED")
        key = (ix, iy)
        if key not in highest or face.centroid_m[2] > highest[key].centroid_m[2]:
            highest[key] = face
    return tuple(highest[key] for key in sorted(highest))


def gaussian_face_fraction(bounds, center, radius, cutoff=None):
    """Unnormalized Gaussian fraction on one rectangle, optionally disk-clipped.

    Integrate locally; no global target-power correction/scaling is performed.
    The analytic full-face integral is used when wholly inside the cutoff.
    """
    x0,x1,y0,y1 = bounds
    u0,u1 = (x0-center[0])/radius, (x1-center[0])/radius
    v0,v1 = (y0-center[1])/radius, (y1-center[1])/radius
    root = math.sqrt(2)
    full = .25*(math.erf(root*u1)-math.erf(root*u0))*(math.erf(root*v1)-math.erf(root*v0))
    if cutoff is None or max(u0*u0,u1*u1)+max(v0*v0,v1*v1) <= cutoff*cutoff:
        return full
    nearest_u = min(max(0.0,u0),u1)
    nearest_v = min(max(0.0,v0),v1)
    if nearest_u**2+nearest_v**2 >= cutoff**2:
        return 0.0
    lo,hi = max(u0,-cutoff), min(u1,cutoff)
    def integrand(u):
        half = math.sqrt(max(0,cutoff*cutoff-u*u))
        a,b = max(v0,-half),min(v1,half)
        return 0.0 if b <= a else math.exp(-2*u*u)/math.sqrt(2*math.pi)*(math.erf(root*b)-math.erf(root*a))
    points = {0.0}
    for v in (v0,v1):
        if abs(v)<cutoff:
            edge = math.sqrt(cutoff*cutoff-v*v)
            points.update((-edge,edge))
    return quad(integrand,lo,hi,points=sorted(p for p in points if lo<p<hi),
                epsabs=1e-14,epsrel=1e-11)[0]


def projected_gaussian_load(mesh, active_ids, center_xy, radius, power_W, cutoff,
                            interface_z, *, policy=TOPMOST, target_z=None):
    if radius<=0 or power_W<0 or cutoff<=0 or not np.all(np.isfinite([*center_xy,radius,power_W,cutoff,interface_z])):
        raise ValueError("INVALID_GAUSSIAN_SOURCE")
    if policy not in (TOPMOST,LEGACY_CONTROL):
        raise ValueError("UNKNOWN_SOURCE_MAPPING_POLICY")
    if policy==LEGACY_CONTROL and target_z is None:
        raise ValueError("LEGACY_CONTROL_REQUIRES_TARGET_Z")
    targets = topmost_active_faces(mesh,active_ids)
    flux, full_intercepted, new, previous, cut_tail, intentional_loss = {},0.,0.,0.,0.,0.
    for face in targets:
        coords = mesh.node_coordinates_m[np.asarray(face.node_ids)-1]
        bounds = (coords[:,0].min(),coords[:,0].max(),coords[:,1].min(),coords[:,1].max())
        full = power_W*gaussian_face_fraction(bounds,center_xy,radius)
        cut = power_W*gaussian_face_fraction(bounds,center_xy,radius,cutoff)
        full_intercepted += full
        if policy==LEGACY_CONTROL and not math.isclose(face.centroid_m[2],target_z,rel_tol=0,abs_tol=1e-12):
            intentional_loss += full
            continue
        cut_tail += full-cut
        if cut>0:
            flux[(face.element_id,face.face_number)] = cut/face.area_m2
        if face.centroid_m[2]>interface_z+1e-12:
            new += cut
        else:
            previous += cut
    spill = power_W-full_intercepted
    if spill < -1e-12*max(1,power_W):
        raise RuntimeError("OVERLAPPING_PROJECTED_SURFACES")
    area_lookup = {(f.element_id,f.face_number):f.area_m2 for f in targets}
    applied = sum(q*area_lookup[k] for k,q in flux.items())
    audit = dict(mapping_policy=policy, P_nominal_W=power_W,
        P_to_active_new_layer_W=new, P_to_exposed_previous_layer_W=previous,
        P_physical_optical_spillover_W=spill,
        P_numerical_integration_error_W=cut_tail,
        numerical_error_definition="SIGNED_FULL_INTERCEPTED_MINUS_LOCALLY_INTEGRATED_CUTOFF_FLUX; NO_RENORMALIZATION",
        P_FE_applied_total_W=applied, P_physically_intercepted_reference_W=full_intercepted,
        intentional_legacy_control_loss_W=intentional_loss,
        source_partition_residual_W=power_W-(new+previous+spill+cut_tail+intentional_loss),
        FE_partition_residual_W=applied-new-previous,
        topmost_face_count=len(targets), loaded_face_count=len(flux),
        fe_intercepted_thermal_power_W=applied)
    return flux,targets,audit


def dual_projected_source_flux(mesh,active_ids,beam_a_x,spec,base,coupling,cutoff,*,policy=TOPMOST):
    laser = base["laser"]
    power = coupling*float(spec["integrated_power_per_beam_W"])
    if spec["shape"]!="GAUSSIAN":
        raise ValueError("CORRECTED_MAPPING_REQUIRES_DECLARED_GAUSSIAN")
    total, audits, targets = {},{},()
    for beam,x in (("A",beam_a_x),("B",beam_a_x+laser["longitudinal_separation_m"])):
        config = laser[f"beam_{beam}"]
        radius = config["spot_diameter_m"]/2
        flux,targets,audit = projected_gaussian_load(mesh,active_ids,
            (x,config["target_center_definition_m"][1]),radius,power,cutoff,
            base["geometry"]["previously_deposited_composite"]["z_extent_m"][1],
            policy=policy,target_z=config["target_center_definition_m"][2])
        for key,q in flux.items():
            total[key]=total.get(key,0.0)+q
        audits[beam]=dict(audit,x_m=x,y_m=config["target_center_definition_m"][1])
    return total,targets,audits
