"""Integrate a prescribed surface footprint over the visible structured faces."""

from dataclasses import dataclass
from math import cos, erf, exp, fsum, pi, sin, sqrt

import numpy as np
from scipy.integrate import quad

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.laser_source.exposed_mapping import gaussian_face_fraction


@dataclass(frozen=True)
class TopFace:
    face: object
    bounds: tuple[float, float, float, float]
    cell: object


def top_faces(frame, mesh, cells):
    """Reuse the exact exposure list used by the thermal decks and convection."""
    highest = {}
    for face in frame.convection_faces:
        if not face.upward:
            continue
        column = tuple(face.centroid_m[:2])
        if column not in highest or face.centroid_m[2] > highest[column].centroid_m[2]:
            highest[column] = face
    faces = []
    for face in highest.values():
        corners = mesh.node_xyz_m[np.asarray(face.node_ids)-1]
        x, y, z = corners.T
        require(np.ptp(z) <= 1e-12 and np.isclose(np.ptp(x)*np.ptp(y), face.area_m2, rtol=1e-10, atol=0),
                "A vertical surface footprint requires horizontal rectangular faces")
        faces.append(TopFace(face, (float(x.min()), float(x.max()), float(y.min()), float(y.max())),
                             cells[face.element_id-1]))
    return tuple(faces)


def ellipse_fraction(bounds, center, radii, angle, cutoff):
    """Integrate exp(-2 r²) in ellipse coordinates with a clipped inner erf integral."""
    rx, ry = radii
    x0, x1, y0, y1 = bounds
    cx, cy = center
    angle_cos, angle_sin = cos(angle), sin(angle)
    if rx == ry:
        return gaussian_face_fraction(bounds, center, rx, cutoff)
    size = max(radii)
    rx, ry = rx/size, ry/size
    a = (angle_cos/rx)**2+(angle_sin/ry)**2
    b = angle_cos*angle_sin*(rx**-2-ry**-2)
    c = (angle_sin/rx)**2+(angle_cos/ry)**2
    determinant = (rx*ry)**-2
    gamma = determinant/c
    u0, u1, v0, v1 = ((x0-cx)/size, (x1-cx)/size, (y0-cy)/size, (y1-cy)/size)
    reach = cutoff/sqrt(gamma)
    lo, hi = max(u0, -reach), min(u1, reach)
    if lo >= hi or min(max(0., v0), v1)**2*determinant/a >= cutoff**2:
        return 0.
    scale = sqrt(2*c)
    factor = 1/(sqrt(pi)*scale*rx*ry)

    def strip(u):
        middle = -b*u/c
        half = sqrt(max(0., (cutoff*cutoff-gamma*u*u)/c))
        lower, upper = max(v0, middle-half), min(v1, middle+half)
        if upper <= lower:
            return 0.
        return factor*exp(-2*gamma*u*u)*(erf(scale*(upper-middle))-erf(scale*(lower-middle)))

    breaks = [0.]
    for v in (v0, v1):
        discriminant = a*cutoff**2-determinant*v*v
        if discriminant > 0:
            root = sqrt(discriminant)
            breaks.extend(((-b*v-root)/a, (-b*v+root)/a))
    return quad(strip, lo, hi, points=sorted({p for p in breaks if lo < p < hi}), epsabs=1e-13, epsrel=1e-10)[0]


def project(faces, xyz, radii, angle, cutoff, power, target_z):
    """Map one beam. A material column can intercept flux on at most one top face."""
    mapped = []
    skipped = []
    hit = None
    tail = exp(-2*cutoff**2)*power
    cx, cy = xyz[:2]
    rx, ry = radii
    rx_proj = cutoff*sqrt((rx*cos(angle))**2+(ry*sin(angle))**2)
    ry_proj = cutoff*sqrt((rx*sin(angle))**2+(ry*cos(angle))**2)
    for item in faces:
        x0, x1, y0, y1 = item.bounds
        face, cell = item.face, item.cell
        z = face.centroid_m[2]
        eligible = target_z is None or abs(z-target_z) <= 1e-12
        if eligible and x0 <= cx <= x1 and y0 <= cy <= y1:
            hit = z if hit is None else max(hit, z)
        if power == 0 or x1 <= cx-rx_proj or x0 >= cx+rx_proj or y1 <= cy-ry_proj or y0 >= cy+ry_proj:
            continue
        watts = power*ellipse_fraction(item.bounds, (cx, cy), radii, angle, cutoff)
        if watts <= 0:
            continue
        if not eligible:
            skipped.append(watts)
            continue
        mapped.append({"element":face.element_id, "face":face.face_number, "area_m2":face.area_m2,
                       "z_m":z, "material":cell.track.material, "track":cell.track.name,
                       "layer":cell.track.layer, "initially_existing":cell.existing,
                       "power_W":watts, "flux_W_m2":watts/face.area_m2})
    existing = fsum(r["power_W"] for r in mapped if r["initially_existing"])
    deposited = fsum(r["power_W"] for r in mapped if not r["initially_existing"])
    filtered = fsum(skipped)
    total = fsum(r["flux_W_m2"]*r["area_m2"] for r in mapped)
    outside = power-fsum((tail, filtered, existing, deposited))
    tol = 1e-12*max(1., power)
    require(outside >= -tol and abs(total-existing-deposited) <= tol, "Surface footprint power does not close")
    outside = max(0., outside)
    return {"center_intercept_m":None if hit is None else [cx, cy, hit], "faces":mapped,
            "P_nominal_W":power, "P_FE_applied_total_W":total,
            "P_to_exposed_previous_layer_W":existing, "P_to_active_new_layer_W":deposited,
            "P_outside_cutoff_W":tail, "P_outside_active_footprint_W":outside,
            "P_filtered_by_target_Z_W":filtered,
            "source_partition_residual_W":power-fsum((total, tail, outside, filtered)),
            "FE_partition_residual_W":total-existing-deposited}
