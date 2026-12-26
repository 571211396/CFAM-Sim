"""Small independent SI thermal reference for the multitrack compile/replay gate."""

from dataclasses import dataclass

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_platform_phase3.replay import GAUSS8, HEX8, Projection, shape_weights
from ansys_simulation_agent.apdl_platform_phase4.engine import ThermalTrial


@dataclass(frozen=True)
class ThermalMaterial:
    density: float
    heat_capacity: float
    conductivity_W_mK: tuple[float, float, float]
    birth_K: float

    def __post_init__(self):
        values=(*self.conductivity_W_mK,self.density,self.heat_capacity,self.birth_K)
        require(len(self.conductivity_W_mK)==3 and np.isfinite(values).all() and min(values)>0,
                "Positive SI density, heat capacity, local conductivity and birth temperature are required")


class OfflineHeat:
    """HEX8 conduction, lumped nodal heat capacity, backward Euler and face film."""

    def __init__(self, mesh, materials, ambient_K, film_W_m2K):
        require(np.isfinite([ambient_K,film_W_m2K]).all() and ambient_K>0 and film_W_m2K>=0,
                "Invalid thermal boundary")
        self.mesh,self.ambient,self.film=mesh,float(ambient_K),float(film_W_m2K)
        require(len(mesh.node_ids)<=1024,"The offline reference uses a bounded dense nodal solve")
        cards=[materials[int(i)] for i in mesh.material_ids]
        self.birth_K=np.array([c.birth_K for c in cards])
        self.capacity_by_corner=np.array([c.density*c.heat_capacity for c in cards])*mesh.volume_m3/8
        q=Projection(mesh,"gauss8")
        basis=1+GAUSS8[:,None,:]*HEX8
        natural=np.stack([HEX8[:,i]*np.delete(basis,i,axis=-1).prod(axis=-1)/8 for i in range(3)],axis=-1)
        xyz=mesh.node_xyz_m[mesh.connectivity]
        jacobian=np.einsum("eid,qik->eqdk",xyz,natural)
        grad=np.einsum("qij,eqjd->eqid",natural,np.linalg.inv(jacobian))
        k_local=np.array([np.diag(c.conductivity_W_mK) for c in cards])
        k_global=mesh.axes @ k_local @ mesh.axes.transpose(0,2,1)
        self.ke=np.einsum("eqid,edb,eqjb,eq->eij",grad,k_global,grad,q.volume_m3)
        require(np.max(np.abs(self.ke.sum(axis=2)))<=1e-12,"Element conduction fails to conserve heat")
        self.point_weights=shape_weights(GAUSS8)

    def lump(self, element_mask):
        out=np.zeros(len(self.mesh.node_ids))
        np.add.at(out,self.mesh.connectivity[element_mask].ravel(),np.repeat(self.capacity_by_corner[element_mask],8))
        return out

    def seed(self, before, previous, frame):
        old_cap=self.lump(previous)
        born_cap=self.lump(frame.born)
        new_nodes=(old_cap==0)&(born_cap>0)
        result=before.copy()
        values=np.zeros_like(before)
        np.add.at(values,self.mesh.connectivity[frame.born].ravel(),
                  np.repeat((self.capacity_by_corner*self.birth_K)[frame.born],8))
        result[new_nodes]=values[new_nodes]/born_cap[new_nodes]
        return result

    def prepare(self, frame, before, seed):
        """Return a fixed active-set time-step operator accepting Phase 4 HGEN."""
        nodes=len(self.mesh.node_ids)
        capacity=self.lump(frame.active)
        old=self.lump(frame.active & ~frame.born)
        dt=float(frame.right_s-frame.left_s)
        fixed_load=np.zeros(nodes)
        face_film=np.zeros(nodes)
        laser=0.
        for face in frame.convection_faces:
            index=np.asarray(face.node_ids)-1
            face_film[index]+=self.film*face.area_m2/4
            load=frame.heat.get((face.element_id,face.face_number),0.)*face.area_m2
            fixed_load[index]+=load/4
            laser+=load*dt
        require(abs(laser-dt*frame.source_audit["P_FE_applied_total_W"])<=1e-12,
                "Surface heat load was not preserved by the nodal integrals")
        assembly=np.diag(capacity+dt*face_film)
        for e in np.flatnonzero(frame.active):
            ij=self.mesh.connectivity[e]
            assembly[np.ix_(ij,ij)]+=dt*self.ke[e]
        active=capacity>0
        storage_before=float(np.dot(old,before-self.ambient))
        birth=float(np.dot(capacity-old,seed-self.ambient))
        rhs=capacity*(seed-self.ambient)+dt*fixed_load
        operator=assembly[np.ix_(active,active)]

        def solve(hgen):
            hgen=np.asarray(hgen)
            require(hgen.shape==frame.active.shape and np.isfinite(hgen).all() and np.all(hgen>=0)
                    and not hgen[~frame.active].any(),"HGEN outside the active material domain")
            reaction=np.zeros(nodes)
            np.add.at(reaction,self.mesh.connectivity.ravel(),np.repeat(hgen*self.mesh.volume_m3/8,8))
            rise=np.linalg.solve(operator,(rhs+dt*reaction)[active])
            values=seed.copy()
            values[active]=self.ambient+rise
            loss=dt*float(np.dot(face_film[active],rise))
            storage=float(np.dot(capacity[active],rise))-storage_before
            return ThermalTrial(frame.index,frame.right_s,values,hgen,self.mesh.volume_m3,
                                laser,birth,loss,storage,"OFFLINE_FULL_INTEGRATION_HEX8_BACKWARD_EULER")
        return solve
