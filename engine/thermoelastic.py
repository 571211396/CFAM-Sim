"""Small-strain, one-way thermoelastic reference solver for structured 8-node solids."""
from __future__ import annotations

from dataclasses import dataclass
import itertools
from pathlib import Path
import tomllib
import warnings

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import MatrixRankWarning, spsolve
from scipy.spatial import cKDTree


from cure_config import check_keys, real

SIGNS = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                  [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],dtype=float)
POINTS = tuple(itertools.product((-1/np.sqrt(3),1/np.sqrt(3)), repeat=3))
DOF = {"UX":0,"UY":1,"UZ":2}


def triple(data, name):
    if not isinstance(data, list) or len(data)!=3:
        raise ValueError(f"{name} requires three values")
    return np.array([real(x,name) for x in data])


@dataclass(frozen=True)
class Elastic:
    E_Pa: np.ndarray
    nu_xy_yz_xz: np.ndarray
    G_Pa: np.ndarray
    alpha_1_K: np.ndarray
    reference_K: float
    birth_reference: str
    source: str

    @classmethod
    def parse(cls, data):
        common = ("symmetry","alpha_1_K","reference_K","birth_reference","source")
        mode=data.get("symmetry")
        if mode == "isotropic":
            check_keys(data, (*common,"E_Pa","nu"))
            e=real(data["E_Pa"],"Young's modulus",positive=True)
            nu=real(data["nu"],"Poisson's ratio")
            if not -1 < nu < .5:
                raise ValueError("Isotropic Poisson ratio must be between -1 and .5")
            E, ratios, G = np.repeat(e,3), np.repeat(nu,3), np.repeat(e/(2*(1+nu)),3)
            alpha=np.repeat(real(data["alpha_1_K"],"CTE"),3)
        elif mode == "orthotropic":
            check_keys(data, (*common,"E_xyz_Pa","nu_xy_yz_xz","G_xy_yz_xz_Pa"))
            E,ratios,G= (triple(data[key],key) for key in ("E_xyz_Pa","nu_xy_yz_xz","G_xy_yz_xz_Pa"))
            alpha=triple(data["alpha_1_K"],"directional secant CTE")
        else:
            raise ValueError("Only isotropic and orthotropic elasticity are supported")
        ref=real(data["reference_K"],"stress-free reference temperature",positive=True)
        mode=data["birth_reference"]
        source=data["source"]
        if mode not in ("material","seed_field") or not isinstance(source,str) or not source.strip():
            raise ValueError("Material/birth reference policy and property source are required")
        card=cls(E,ratios,G,alpha,ref,mode,source)
        card.stiffness()
        return card

    def stiffness(self):
        if min(*self.E_Pa,*self.G_Pa)<=0:
            raise ValueError("Elastic and shear moduli must be positive")
        S=np.diag(1/np.r_[self.E_Pa,self.G_Pa])
        for (i,j),nu in zip(((0,1),(1,2),(0,2)), self.nu_xy_yz_xz, strict=True):
            S[i,j]=S[j,i]=-nu/self.E_Pa[i]
        if np.linalg.eigvalsh(S).min()<=0.:
            raise ValueError("Orthotropic compliance is not positive definite")
        return np.linalg.inv(S)

    def global_law(self, basis):
        local=self.stiffness()
        D=np.empty_like(local)
        for index, strain in enumerate(np.eye(6)):
            eps=basis@voigt_tensor(strain,engineering=True)@basis.T
            stress=voigt_tensor(local@tensor_voigt(eps,engineering=True))
            D[:,index]=tensor_voigt(basis.T@stress@basis)
        CTE=tensor_voigt(basis.T@np.diag(self.alpha_1_K)@basis,engineering=True)
        return D,CTE


def voigt_tensor(vector, engineering=False):
    x,y,z,xy,yz,xz=vector
    if engineering:
        xy,yz,xz=xy/2,yz/2,xz/2
    return np.array([[x,xy,xz],[xy,y,yz],[xz,yz,z]])


def tensor_voigt(tensor, engineering=False):
    a=2 if engineering else 1
    return np.array([tensor[0,0],tensor[1,1],tensor[2,2],a*tensor[0,1],a*tensor[1,2],a*tensor[0,2]])


def read_config(file):
    doc=tomllib.loads(Path(file).read_text(encoding="utf-8"))
    check_keys(doc,("stress",))
    raw=doc["stress"]
    check_keys(raw,("materials","constraints"))
    if not raw["materials"] or not isinstance(raw["constraints"],list):
        raise ValueError("Explicit structural materials and constraints are required")
    return {m:Elastic.parse(v) for m,v in raw["materials"].items()}, raw["constraints"]


def node_map(thermal_m, structural_m):
    """Exact geometry pairing. A mesh change requires a separately validated transfer."""
    if len(thermal_m)!=len(structural_m):
        raise ValueError("Only coincident-mesh temperature transfer is supported")
    dist, index=cKDTree(thermal_m).query(structural_m)
    if np.max(dist)>1e-12 or len(np.unique(index))!=len(index):
        raise ValueError("Temperature-to-structure coordinates are not one-to-one")
    return index


def brick(point, coordinates):
    factor=1.+SIGNS*np.asarray(point)
    N=np.prod(factor,axis=1)/8
    deriv=np.column_stack([SIGNS[:,i]*np.prod(np.delete(factor,i,axis=1),axis=1)/8 for i in range(3)])
    J=coordinates.T@deriv
    weight=np.linalg.det(J)
    if not np.isfinite(weight) or weight<=0.:
        raise ValueError("Non-positive solid Jacobian")
    x,y,z=np.linalg.solve(J.T,deriv.T)
    B=np.zeros((6,24))
    B[0,::3]=x
    B[1,1::3]=y
    B[2,2::3]=z
    B[3,::3],B[3,1::3]=y,x
    B[4,1::3],B[4,2::3]=z,y
    B[5,::3],B[5,2::3]=z,x
    return N,B,weight


def prescribed(mesh, active_nodes, specs):
    xyz=mesh.coordinates_m
    fixed={}
    for spec in specs:
        check_keys(spec, ("dofs",), ("point_m","face","value_m"),"constraint")
        if "point_m" in spec and "face" not in spec:
            at=triple(spec["point_m"],"constraint coordinate")
            match=np.all(np.isclose(xyz,at,rtol=0,atol=1e-12),axis=1)
            if match.sum()!=1:
                raise ValueError("A point constraint must resolve to one mesh node")
        elif "face" in spec and "point_m" not in spec:
            face=spec["face"]
            if face == "all":
                match=np.ones(len(xyz),bool)
            elif face in ("xmin","xmax","ymin","ymax","zmin","zmax"):
                axis=ord(face[0])-ord("x")
                end=(np.min if face[1:]=="min" else np.max)(xyz[:,axis])
                match=np.isclose(xyz[:,axis],end,rtol=0,atol=1e-12)
            else:
                raise ValueError("Unknown structural constraint face")
        else:
            raise ValueError("Choose one face or point per constraint")
        value=real(spec.get("value_m",0.),"prescribed displacement")
        for dof in spec["dofs"]:
            if dof not in DOF:
                raise ValueError(f"Unknown structural dof {dof}")
            for node in np.flatnonzero(match & active_nodes):
                key=3*node+DOF[dof]
                if key in fixed and fixed[key]!=value:
                    raise ValueError("Conflicting prescribed displacements")
                fixed[key]=value
    return fixed


def check_rigid_modes(mesh, active, fixed):
    cells=mesh.connectivity[active]
    x=np.repeat(cells[:,0],7)
    y=cells[:,1:].ravel()
    n=len(mesh.coordinates_m)
    _,component=connected_components(coo_matrix((np.ones(len(x)),(x,y)),shape=(n,n)),directed=False)
    unique=np.unique(cells)
    for group in np.unique(component[unique]):
        nodes=unique[component[unique]==group]
        xyz=mesh.coordinates_m[nodes]
        span=np.ptp(xyz,axis=0).max()
        if span<=0:
            raise ValueError("Structural component has no positive span")
        coord=(xyz-xyz.mean(0))/span
        modes=[]
        for i,node in enumerate(nodes):
            for j in range(3):
                if 3*node+j in fixed:
                    modes.append(np.r_[np.eye(3)[j],np.cross(coord[i],np.eye(3)[j])])
        if len(modes)<6 or np.linalg.matrix_rank(np.asarray(modes))<6:
            raise ValueError("Constraints leave rigid-body modes in an active component")


class ElasticHistory:
    """Keep per-cell reference temperature and deformation from the actual birth step."""
    def __init__(self, mesh, materials, constraints):
        mesh.validate()
        if set(materials)!=set(mesh.materials):
            raise ValueError("Every active material needs structural properties of known provenance")
        self.mesh,self.materials,self.constraints=mesh,materials,constraints
        self.alive=np.zeros(mesh.count,bool)
        self.u=np.zeros((len(mesh.coordinates_m),3))
        self.ref_T=np.full((mesh.count,8),np.nan)
        self.ref_u=np.full((mesh.count,24),np.nan)
        self.step=0

    def solve(self, step, active, seed_K, temperature_K):
        mesh=self.mesh
        n=len(mesh.coordinates_m)
        active=np.asarray(active)
        seed_K,temperature_K=np.asarray(seed_K),np.asarray(temperature_K)
        if (step!=self.step+1 or active.dtype!=bool or active.shape!=self.alive.shape or
                np.any(self.alive & ~active) or not active.any() or seed_K.shape!=(n,) or
                temperature_K.shape!=(n,) or not np.isfinite(seed_K).all() or not np.isfinite(temperature_K).all()
                or np.any(seed_K<=0) or np.any(temperature_K<=0)):
            raise ValueError("Malformed thermal state or nonconsecutive structural increment")
        ref_T,ref_u=self.ref_T.copy(),self.ref_u.copy()
        M=np.zeros(3*n)
        rows,cols,values,elements=[],[],[],[]
        for e in np.flatnonzero(active):
            nodes=mesh.connectivity[e]
            ids=(3*nodes[:,None]+np.arange(3)).ravel()
            card=self.materials[mesh.materials[e]]
            if not self.alive[e]:
                initial=bool(mesh.initially_active[e]) if mesh.initially_active is not None else step==1
                birth_seed=not initial and card.birth_reference=="seed_field"
                ref_T[e]=seed_K[nodes] if birth_seed else card.reference_K
                ref_u[e]=self.u[nodes].ravel() if birth_seed else 0.
            D,cte=card.global_law(mesh.material_axes[e])
            gauss=[]
            K=np.zeros((24,24))
            f=np.zeros(24)
            for point in POINTS:
                N,B,w=brick(point,mesh.coordinates_m[nodes])
                eigen=B@ref_u[e]+cte*(N@(temperature_K[nodes]-ref_T[e]))
                K+=(B.T@D@B)*w
                f+=(B.T@D@eigen)*w
                gauss.append((B,w,eigen))
            if not np.isclose(sum(g[1] for g in gauss),mesh.volume_m3[e],rtol=1e-9,atol=0):
                raise ValueError("Structural finite-element volume differs from signed thermal geometry")
            M[ids]+=f
            rows.extend(np.repeat(ids,24))
            cols.extend(np.tile(ids,24))
            values.extend(K.ravel())
            elements.append((e,ids,D,gauss))
        K=coo_matrix((values,(rows,cols)),shape=(3*n,3*n)).tocsr()
        present=np.isin(np.arange(n),mesh.connectivity[active])
        fixed=prescribed(mesh,present,self.constraints)
        check_rigid_modes(mesh,active,fixed)
        fixed_i=np.array(sorted(fixed),dtype=int)
        kept=np.flatnonzero(np.repeat(present,3))
        free=np.setdiff1d(kept,fixed_i)
        u=np.zeros(3*n)
        u[fixed_i]=[fixed[k] for k in fixed_i]
        if len(free):
            with warnings.catch_warnings():
                warnings.simplefilter("error",MatrixRankWarning)
                u[free]=spsolve(K[free][:,free],M[free]-K[free]@u)
        reaction=K@u-M
        if not np.isfinite(u).all() or np.linalg.norm(reaction[free])>1e-8*max(1.,np.linalg.norm(M)):
            raise ValueError("Structural equilibrium was not proven")
        strain=np.full((mesh.count,6),np.nan)
        elastic=np.full_like(strain,np.nan)
        stress=np.full_like(strain,np.nan)
        for e,ids,D,gauss in elements:
            volume=mesh.volume_m3[e]
            strain[e]=sum(w*(B@u[ids]) for B,w,_ in gauss)/volume
            elastic[e]=sum(w*(B@u[ids]-eig) for B,w,eig in gauss)/volume
            stress[e]=D@elastic[e]
        self.alive,self.u,self.ref_T,self.ref_u,self.step=active.copy(),u.reshape(n,3),ref_T,ref_u,step
        return {"displacement_m":np.where(present[:,None],self.u,np.nan),
                "reaction_N":reaction.reshape(n,3),"strain_engineering":strain,
                "elastic_strain_engineering":elastic,"stress_Pa":stress,"reference_K_per_cell_node":ref_T}
