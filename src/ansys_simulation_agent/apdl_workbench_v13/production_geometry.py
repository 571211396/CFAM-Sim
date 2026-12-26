"""Compact exposed-face lifetimes for a monotone, conforming deposition mesh."""

from collections.abc import Sequence

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_workbench_v12.beam_projection import TopFace
from ansys_simulation_agent.deposition.surface import ExposedFace, _FACE_LOCAL_NODES


LATTICE_LIMIT = 80_000
NODE_LIMIT = 56_000
SOLID_LIMIT = 42_000
STEP_LIMIT = 2_400
# The largest signed float64 reference stays below the protected-read 1 GiB cap.
NODE_STEP_LIMIT = 121_000_000
FACE_LIMIT = 70_000
CHANNEL = "PRODUCTION"
REFERENCE_LIMITS = (115_000,80_000,62_000,4_800,300_000_000)


class Exposed(Sequence):
    def __init__(self, book, ids):
        self.book, self.ids = book, ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        if isinstance(index,slice):
            return Exposed(self.book,self.ids[index])
        return self.book.faces[self.ids[index]]

    def __iter__(self):
        return (self.book.faces[i] for i in self.ids)


class Faces:
    """Each outward HEX8 face is exposed over exactly one half-open step interval."""

    def __init__(self, mesh, cells, steps):
        connectivity = mesh.connectivity
        local = np.asarray(list(_FACE_LOCAL_NODES.values()))
        corners = connectivity[:,local].reshape((-1,4))
        _, groups, counts = np.unique(np.sort(corners,axis=1),axis=0,return_inverse=True,return_counts=True)
        require(np.all((counts==1)|(counts==2)),"实体面非流形")
        order = np.argsort(groups,kind="stable")
        ends = np.cumsum(counts)
        pairs = ends[counts==2]-2
        a,b = order[pairs],order[pairs+1]
        mate = np.full(len(corners),-1)
        mate[a],mate[b] = b//6,a//6
        born = np.maximum(mesh.first_active_step,1)
        first = np.repeat(born,6)
        end = np.where(mate<0,steps+1,born[mate])
        keep = np.flatnonzero(first<end)
        require(len(keep)<=FACE_LIMIT,"物理暴露面目录超出生产预算")
        self.begin,self.end = first[keep],end[keep]
        self.owner,self.number = keep//6+1,keep%6+1
        self.nodes = corners[keep]
        xyz = mesh.node_xyz_m[self.nodes]
        p = xyz.mean(axis=1)
        offset = p-mesh.node_xyz_m[connectivity[self.owner-1]].mean(axis=1)
        normal = np.cross(xyz[:,1]-xyz[:,0],xyz[:,3]-xyz[:,0])
        self.areas = np.linalg.norm(normal,axis=1)
        require(np.all(self.areas>0),"存在零面积外露面")
        normal /= self.areas[:,None]
        normal[np.einsum("ij,ij->i",normal,offset)<0] *= -1
        self.faces = tuple(ExposedFace(int(e),int(f),tuple(map(int,n+1)),tuple(c),tuple(o),float(s))
                           for e,f,n,c,o,s in zip(self.owner,self.number,self.nodes,p,normal,self.areas,strict=True))
        self.index = {(f.element_id,f.face_number):i for i,f in enumerate(self.faces)}
        self.up = np.flatnonzero(normal[:,2]>.5)
        top_xyz = xyz[self.up]
        low,high = top_xyz.min(axis=1),top_xyz.max(axis=1)
        require(np.allclose((high[:,0]-low[:,0])*(high[:,1]-low[:,1]),self.areas[self.up],rtol=1e-10,atol=0)
                and np.all(high[:,2]-low[:,2]<=1e-12),"生产表面光斑要求水平矩形受照面")
        self.bounds = np.column_stack((low[:,0],high[:,0],low[:,1],high[:,1]))
        self.top = tuple(TopFace(self.faces[i],tuple(bound),cells[self.owner[i]-1])
                         for i,bound in zip(self.up,self.bounds,strict=True))
        self.steps = steps

    def exposed(self, step):
        return Exposed(self,np.flatnonzero((self.begin<=step)&(step<self.end)).astype(np.int32))

    def footprint(self, step, point, radii, cutoff):
        x,y = point[:2]
        bound = max(radii)*cutoff
        x0,x1,y0,y1 = self.bounds.T
        local = (x1>=x-bound)&(x0<=x+bound)&(y1>=y-bound)&(y0<=y+bound)
        hits = np.flatnonzero(local)
        ids = self.up[hits]
        hits = hits[(self.begin[ids]<=step)&(step<self.end[ids])]
        # All occupied columns are supported at birth. No exposed upward
        # interior face can coexist with a higher occupied cell in its column.
        return (self.top[i] for i in hits)

    def area(self, key):
        return self.areas[self.index[key]]
