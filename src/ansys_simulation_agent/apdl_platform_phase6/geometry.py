"""Compile a shared structured HEX8 occupancy, clock and source schedule."""

from dataclasses import dataclass
from fractions import Fraction
from math import ceil
from types import SimpleNamespace

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import Mesh, require
from ansys_simulation_agent.deposition.surface import exposed_faces
from ansys_simulation_agent.laser_source.exposed_mapping import projected_gaussian_load
from ansys_simulation_agent.models.thermal_block import StructuredThermalBlock
from ansys_simulation_agent.orientation.fiber_path import FiberPathOrientation, PolylinePath
from .paths import Motion, Track, arc_fractions


@dataclass(frozen=True)
class Existing:
    track: Track
    xy_bounds_m: tuple[float, float, float, float]


@dataclass(frozen=True)
class Cell:
    track: Track
    time_s: Fraction
    rotation: np.ndarray
    existing: bool
    motion: int | None


@dataclass(frozen=True)
class Interval:
    index: int
    left_s: Fraction
    right_s: Fraction
    motion: int
    active: np.ndarray
    born: np.ndarray
    convection_faces: tuple
    heat: dict
    source_audit: dict


@dataclass(frozen=True)
class Process:
    mesh: Mesh
    cells: tuple[Cell, ...]
    motions: tuple[Motion, ...]
    intervals: tuple[Interval, ...]
    overlaps: tuple[dict, ...]


def orientation(track, direction=None):
    if track.fiber_angle_deg is None:
        require(direction is not None,"Existing tracks require an explicit fiber angle")
    else:
        a=np.deg2rad(track.fiber_angle_deg)
        direction=(np.cos(a),np.sin(a),0.)
    path=PolylinePath(((0.,0.,0.),tuple(direction)), "straight")
    return FiberPathOrientation(path).assign([1],[[0.,0.,0.]]).records[0].rotation_matrix


def timeline(motions,birth_times,max_step):
    require(motions and isinstance(max_step,Fraction) and max_step>0,"A positive exact time increment is required")
    end=Fraction(0)
    releases=[]
    for motion in motions:
        require(motion.left_s==end,"Process motions must be contiguous from zero")
        end=motion.right_s
        if motion.kind=="release":
            releases.append(end)
    require(end>0 and len(releases)<=1,"Only one fixture release is supported per process")
    bounds=sorted({Fraction(0),*birth_times,*(m.right_s for m in motions)})
    require(bounds[-1]==end and (not releases or releases[0]>0),"Birth/release time is outside the process")
    grid=[]
    for left,right in zip(bounds,bounds[1:]):
        count=ceil((right-left)/max_step)
        require(len(grid)+count<=100_000,"Offline process time grid is too large")
        grid.extend(left+(right-left)*i/count for i in range(count))
    return [*grid,end]


def compile_process(axes, existing, motions, *, max_step, beam_radius_m, cutoff_sigma,
                    overlap_policy="SAME_MATERIAL_FIRST_WINS"):
    require(overlap_policy in {"SAME_MATERIAL_FIRST_WINS","FIRST_DEPOSITION_OWNS_CELL"},
            "Unknown occupied-volume policy")
    require(np.isfinite([beam_radius_m,cutoff_sigma]).all() and beam_radius_m>0 and cutoff_sigma>0,
            "Laser mapping requires positive radius and cutoff")
    block=StructuredThermalBlock.from_coordinate_axes(*axes)
    conn=np.asarray(block.solid_connectivity)-1
    xyz=block.node_coordinates_m
    corners=xyz[conn]
    centroid=corners.mean(axis=1)
    volumes=np.prod(np.ptp(corners,axis=1),axis=1)
    owned={}
    collisions=[]
    track_meta={}

    def declare(track):
        identity=(track.layer,track.name)
        require(track.layer<=block.nz and track_meta.setdefault(identity,track)==track,
                "A track changed material, width or orientation without a new identity")
        return np.flatnonzero((centroid[:,2] > axes[2][track.layer-1]) &
                             (centroid[:,2] < axes[2][track.layer]))

    for entry in existing:
        indices=declare(entry.track)
        x0,x1,y0,y1=entry.xy_bounds_m
        require(x0<x1 and y0<y1 and np.isfinite(entry.xy_bounds_m).all(),"Invalid pre-existing track volume")
        for cell in indices:
            x,y,_=centroid[cell]
            if x0<=x<x1 and y0<=y<y1:
                require(cell not in owned,"Overlapping pre-existing volume has no deposition order")
                owned[cell]=Cell(entry.track,Fraction(0),orientation(entry.track),True,None)
    require(bool(owned),"At least one initially active support region is required")
    for i,motion in enumerate(motions):
        if motion.track is None:
            continue
        track=motion.track
        candidates=declare(track)
        points=np.asarray(motion.points_m)
        k=track.layer-1
        require(np.allclose(points[:,2],axes[2][k+1],rtol=0,atol=1e-12),
                "Deposition toolpath Z must equal the top plane of its assigned layer")
        vectors=np.diff(points,axis=0)
        knots=arc_fractions(points)
        length2=np.sum(vectors[:,:2]**2,axis=1)
        rotations=[orientation(track,segment) for segment in vectors]
        require(np.all(length2>0),"Deposition must have an in-plane tangent")
        for cell in candidates:
            offset=centroid[cell,:2]-points[:-1,:2]
            u=np.clip(np.sum(offset*vectors[:,:2],axis=1)/length2,0.,1.)
            near=np.linalg.norm(offset-u[:,None]*vectors[:,:2],axis=1) <= track.width_m/2+1e-12
            if not near.any():
                continue
            # Cap-and-strip union on the grid. First projected arrival owns a cell.
            j=int(np.flatnonzero(near)[0])
            q=Fraction(f"{knots[j]+u[j]*(knots[j+1]-knots[j]):.12f}")
            time=motion.left_s+(motion.right_s-motion.left_s)*q
            if cell in owned:
                prior=owned[cell]
                require(prior.track.material==track.material or overlap_policy=="FIRST_DEPOSITION_OWNS_CELL",
                        "Different materials claim the same cell without an explicit priority rule")
                if (prior.track.layer,prior.track.name)!=(track.layer,track.name):
                    collisions.append({"template_cell":int(cell+1),"owner":prior.track.name,
                                       "later_track":track.name,"owner_material":prior.track.material,
                                       "later_material":track.material,"volume_m3":float(volumes[cell])})
                continue
            owned[cell]=Cell(track,time,rotations[j],False,i)

    layer_size=block.nx*block.ny
    for n, record in owned.items():
        if record.track.layer>1 and not record.existing:
            below=owned.get(n-layer_size)
            require(below is not None and below.time_s<=record.time_s,
                    "Unsupported overhang or deposition onto an unbuilt lower layer")
    selected=np.array(sorted(owned))
    cells=tuple(owned[i] for i in selected)
    ticks=timeline(motions,{c.time_s for c in cells},max_step)
    slots={t:i+1 for i,t in enumerate(ticks[:-1])}
    require(all(c.existing or c.time_s in slots for c in cells),"A birth event needs a subsequent positive interval")
    birth_steps=np.array([0 if c.existing else slots[c.time_s] for c in cells],dtype=np.int64)
    mesh=Mesh(np.arange(1,len(xyz)+1),xyz.copy(),np.arange(1,len(cells)+1),conn[selected],
              np.array([c.track.material for c in cells]),
              np.array([f"layer{c.track.layer}/{c.track.name}/{'existing' if c.existing else 'deposited'}" for c in cells]),
              np.stack([c.rotation for c in cells]),volumes[selected],birth_steps)
    surface=SimpleNamespace(element_count=len(cells),solid_connectivity=(mesh.connectivity+1).tolist(),
                            node_coordinates_m=xyz,x_coordinates_m=block.x_coordinates_m,
                            y_coordinates_m=block.y_coordinates_m)
    result=[]
    ix=0
    for index,(left,right) in enumerate(zip(ticks,ticks[1:]),1):
        while motions[ix].right_s<=left:
            ix+=1
        motion=motions[ix]
        active=birth_steps<=index
        ids=mesh.element_ids[active]
        faces=exposed_faces(surface,ids)
        heat,audit={},{"P_nominal_W":float(motion.laser_W),"P_FE_applied_total_W":0.,
                       "source_partition_residual_W":0.,"FE_partition_residual_W":0.}
        if motion.laser_W:
            center=motion.position_at((left+right)/2)
            heat,_,audit=projected_gaussian_load(surface,ids,center[:2],beam_radius_m,motion.laser_W,
                                                cutoff_sigma,float(axes[2][1]))
            require(abs(audit["source_partition_residual_W"])<=1e-12 and abs(audit["FE_partition_residual_W"])<=1e-12,
                    "Deposited-source allocation failed its signed-power balance")
        result.append(Interval(index,left,right,ix,active,birth_steps==index,faces,heat,audit))
    return Process(mesh,cells,tuple(motions),tuple(result),tuple(collisions))
