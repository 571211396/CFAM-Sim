"""Bounded large pure-thermal substrate channel with rolling native files."""

from dataclasses import asdict
from functools import cached_property
import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu

from ansys_simulation_agent.apdl_platform_phase2 import decks
from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_platform_phase4.engine import Ledger, ThermalTrial
from ansys_simulation_agent.apdl_platform_phase6 import native_model, native_release
from ansys_simulation_agent.apdl_platform_smp.surface import num, vector_file

from . import recipe, thermal_tracks
from .thermal import CONTACT, ThermalReference


GIB = 1024**3
DEFAULTS = {"wall_seconds": 28_800, "working_GiB": 64, "rss_GiB": 16, "threads": 4}
REFERENCE = "THERMAL_REFERENCE.npy"
REFERENCE_LIMIT_J = 2e-10


def resources(options):
    require(set(options)<=set(DEFAULTS),"未知生产资源选项")
    requested = DEFAULTS | options
    wall,threads = requested["wall_seconds"],requested["threads"]
    require(type(wall) is int and 900<=wall<=43_200 and type(threads) is int and 1<=threads<=4,
            "生产窗口支持 900–43,200 s、1–4 个 SMP 线程")
    for key,minimum,maximum in (("working_GiB",4,80),("rss_GiB",4,20)):
        require(type(requested[key]) in (int,float) and minimum<=requested[key]<=maximum,f"不支持的 {key} 预算")
    return native_release.CAPS | {"wall_seconds":wall,"working_bytes":int(requested["working_GiB"]*GIB),
            "owned_rss_bytes":int(requested["rss_GiB"]*GIB),"startup_ram_bytes":28*GIB,
            "startup_disk_bytes":96*GIB,"job_commit_bytes":24*GIB,"gate_seconds":120,
            "DPF_read_seconds":55,"log_review_bytes":768*1024**2,
            "controller_rss_bytes":5*GIB}, {"name":"ANSYS_BATCH_SMP","threads":threads}


class Heat(ThermalReference):
    """Exact same discretization as the small channel with a fixed sparse pattern."""

    def __init__(self,*args):
        super().__init__(*args)
        n = len(self.mesh.node_ids)
        positions, self.locations = np.unique(self.rows*n+self.cols,return_inverse=True)
        self.columns = (positions%n).astype(np.int32)
        self.indptr = np.searchsorted(positions,np.arange(n+1,dtype=np.int64)*n).astype(np.int32)
        self.diagonal = np.searchsorted(positions,np.arange(n,dtype=np.int64)*(n+1))
        require(np.array_equal(positions[self.diagonal],np.arange(n)*(n+1)),"热矩阵存在孤立自由度")
        self.n, self.pattern_size = n,len(positions)
        self.key, self.prior_active = None,np.zeros(len(self.ke),bool)
        self.k_data = np.bincount(self.locations,weights=(native_model.SURVIVAL*self.ke).ravel(),
                                  minlength=self.pattern_size)
        self.k_locations = self.locations.reshape((-1,64))
        self.matrix_assemblies = 0
        self.factorizations = 0
        self.last_relative_equation_residual = 0.
        self.last_equation_residual_J = 0.

    def lump(self, mask):
        return np.bincount(self.mesh.connectivity[mask].ravel(),
                           weights=np.repeat(self.capacity_by_corner[mask],8),minlength=self.n)

    def _update(self, frame):
        faces = frame.convection_faces
        self.face_book = faces.book
        idx = faces.ids
        if self.key!=id(faces):
            if not hasattr(self,"film_table"):
                films = np.array([self.film_for(f) for f in faces.book.faces])
                self.film_table = films
            weights = self.film_table[idx,0]*faces.book.areas[idx]/4
            nodes = faces.book.nodes[idx].ravel()
            self.film_load = np.bincount(nodes,np.repeat(weights,4),minlength=self.n)
            self.bath_load = np.bincount(nodes,np.repeat(weights*(self.film_table[idx,1]-self.ambient),4),minlength=self.n)
            self.capacity = self.lump(frame.active)
            changed = np.flatnonzero(frame.active!=self.prior_active)
            scale = np.where(frame.active[changed],1.-native_model.SURVIVAL,native_model.SURVIVAL-1.)
            np.add.at(self.k_data,self.k_locations[changed].ravel(),(self.ke[changed]*scale[:,None,None]).ravel())
            self.prior_active = frame.active.copy()
            self.key, self.factor_key = id(faces),None
            self.matrix_assemblies += 1

    def prepare(self, frame, before, seed):
        dt = float(frame.right_s-frame.left_s)
        self._update(frame)
        capacity,film,bath = self.capacity,self.film_load,self.bath_load
        if self.factor_key!=dt:
            values = self.k_data*dt
            values[self.diagonal] += capacity+dt*film
            self.operator = csr_matrix((values,self.columns,self.indptr),shape=(self.n,self.n))
            self.factor = splu(self.operator.tocsc(),permc_spec="MMD_AT_PLUS_A")
            self.factor_key = dt
            self.factorizations += 1
        ids = np.fromiter((self.face_book.index[k] for k in frame.heat),dtype=np.intp,count=len(frame.heat))
        q = np.fromiter(frame.heat.values(),dtype=float,count=len(ids))
        power = q*self.face_book.areas[ids]
        laser = math.fsum(power)
        require(math.isclose(laser,frame.source_audit["P_FE_applied_total_W"],rel_tol=1e-12,abs_tol=1e-12),
                "面热流投影与离散源项不一致")
        nodal = np.bincount(self.face_book.nodes[ids].ravel(),np.repeat(power/4,4),minlength=self.n)
        added = self.lump(frame.born)
        rhs = capacity*(seed-self.ambient)+dt*(nodal+bath)
        prior = float((capacity-added)@(before-self.ambient))
        birth = float(added@(seed-self.ambient))
        factor,operator = self.factor,self.operator

        def solve(hgen):
            require(hgen.shape==frame.active.shape and np.all(hgen==0),"通用大规模纯热通道要求实际 HGEN 为零")
            rise = factor.solve(rhs)
            defect = operator@rise-rhs
            self.last_equation_residual_J = float(np.linalg.norm(defect,ord=1))
            self.last_relative_equation_residual = self.last_equation_residual_J/max(float(np.linalg.norm(rhs,ord=1)),1e-13)
            require(self.last_equation_residual_J <= REFERENCE_LIMIT_J+1e-12*float(np.linalg.norm(rhs,ord=1)),
                    "独立热离散方程未闭合")
            return ThermalTrial(frame.index,frame.right_s,self.ambient+rise,hgen,self.mesh.volume_m3,
                                laser*dt,birth,dt*float(film@rise-bath.sum()),float(capacity@rise)-prior,
                                "INDEPENDENT_INCREMENTAL_CSR_SPARSE_HEX8")
        return solve


def activation_runs(elements):
    """Consecutive/homogeneous strided element IDs for the signed EKILL selection."""
    ids = list(map(int,elements))
    at = 0
    while at<len(ids):
        diff = ids[at+1]-ids[at] if at+1<len(ids) else 1
        end = at+1
        while end<len(ids) and ids[end]-ids[end-1]==diff:
            end += 1
        yield ids[at],ids[end-1],diff
        at = end


def sections(left,right,a,b,node=1):
    """Decompose a half-open lifetime into whole segments of the solve clock."""
    if a<=left and right<=b:
        yield node
    elif a<right and left<b:
        middle = (left+right)//2
        yield from sections(left,middle,a,b,2*node)
        yield from sections(middle,right,a,b,2*node+1)


def section_path(left,right,step,node=1):
    yield node
    if right-left>1:
        middle = (left+right)//2
        if step<middle:
            yield from section_path(left,middle,step,2*node)
        else:
            yield from section_path(middle,right,step,2*node+1)


class Model(thermal_tracks.Model):
    resource_options = staticmethod(resources)
    reference_heat = Heat
    production = True

    @cached_property
    def faces(self):
        return self.interval(1).convection_faces.book

    @cached_property
    def film(self):
        values = np.asarray([self.physics.film_for(f) for f in self.faces.faces])
        return values[:,0],values[:,1]

    @cached_property
    def film_sections(self):
        groups = {}
        for i in np.flatnonzero(self.film[0]>0):
            for node in sections(1,self.steps+1,int(self.faces.begin[i]),int(self.faces.end[i])):
                groups.setdefault(node,[]).append(int(i))
        return groups

    def film_ids(self,frame):
        ids = frame.convection_faces.ids
        return ids[self.film[0][ids]>0]

    def laser_ids(self,frame):
        return np.array(sorted(self.faces.index[k] for k in frame.heat),dtype=np.intp)

    def surface_values(self,frame):
        film,laser = self.film_ids(frame),self.laser_ids(frame)
        ids = np.r_[film,laser]
        types = len(laser)
        native_ids = np.r_[film,laser+len(self.faces.faces)]+len(self.conn)+1
        fluxes = np.array([frame.heat[(int(self.faces.owner[i]),int(self.faces.number[i]))] for i in laser])
        return native_ids,ids,len(film),types,fluxes

    def surfaces(self,frame):
        # The inherited command builder only needs the count. Python audit
        # reads native IDs and computes powers from the signed face catalogue.
        return range(len(self.film_ids(frame))+len(frame.heat))

    def film_assets(self):
        for section,indices in sorted(self.film_sections.items()):
            commands = []
            for i in indices:
                eid = i+len(self.conn)+1
                f = self.faces.faces[i]
                commands.extend((f"EN,{eid},"+",".join(map(str,f.node_ids)),
                                 f"SFE,{eid},1,CONV,0,{num(self.film[0][i])}",
                                 f"SFE,{eid},1,CONV,2,{num(self.film[1][i])}"))
            yield f"face_group{section}.inp",commands

    def surface_deck(self,frame):
        yield from ("ET,2,152","KEYOPT,2,4,1","KEYOPT,2,5,0","KEYOPT,2,8,2","KEYOPT,2,13,1",
                    "ET,3,152","KEYOPT,3,4,1","KEYOPT,3,5,0","KEYOPT,3,8,1",
                    f"MP,DENS,{self.face_material},0",f"MAT,{self.face_material}","R,2","R,3","TYPE,2","REAL,2")
        for section in section_path(1,self.steps+1,frame.index):
            if section in self.film_sections:
                yield f"/INPUT,face_group{section},inp"
        if frame.heat:
            yield from ("TYPE,3","REAL,3")
        for i in self.laser_ids(frame):
            face = self.faces.faces[i]
            eid = int(i)+len(self.conn)+len(self.faces.faces)+1
            yield f"EN,{eid},"+",".join(map(str,face.node_ids))
            yield f"SFE,{eid},1,HFLUX,0,{num(frame.heat[(face.element_id,face.face_number)])}"
        yield "ALLSEL,ALL"

    def commands(self,step):
        result = super().commands(step)
        tag = self.tag(step)
        setup = result[f"setup{tag}.inp"]
        i = setup.index("P6READY=0")
        j = next((n for n,line in enumerate(setup[:i]) if line.startswith("EKILL,")),i)
        ids = self.definition.element_ids[~self.interval(step).active]
        selected = [f"ESEL,{'S' if n==0 else 'A'},ELEM,,{first},{last},{stride}"
                    for n,(first,last,stride) in enumerate(activation_runs(ids))]
        setup[j:i] = [*selected,"EKILL,ALL","ALLSEL,ALL"] if selected else []
        start = setup.index("/INPUT,model,inp")
        stop = setup.index(f"/INPUT,film{tag},inp")
        setup.insert(stop+1,"/GOPR")
        setup.insert(start,"/NOPR")
        for name in (f"/INPUT,tunif{tag},inp",f"/INPUT,seed{tag},inp"):
            at = setup.index(name)
            setup[at:at+1] = ["/NOPR",name,"/GOPR"]
        require(len(self.surfaces(self.interval(step)))>0,"生产步需要至少一个受审查的外表面载荷")
        post = result[f"post{tag}.inp"]
        at = post.index("/NOPR")
        count = len(self.surfaces(self.interval(step)))
        post[at:at+1] = [f"*DIM,P6ID,ARRAY,{count}","P6E=0","/NOPR"]
        at = post.index(f"P6E=II+{len(self.conn)}")
        post[at:at+1] = ["P6E=ELNEXT(P6E)","P6ID(II)=P6E"]
        at = post.index(f"*CFOPEN,flux{tag},txt")
        post[at:at] = vector_file(f"sid{tag}","P6ID",count)
        # Preserve SOLVE diagnostics. Fresh /CONFIG output remains enabled.
        return result

    @cached_property
    def schedule_rows(self):
        releases = {m.left_s for m in self.process.motions if m.kind=="release"}
        entries = []
        for f in self.process.intervals:
            motion = self.process.motions[f.motion]
            mid = (f.left_s+f.right_s)/2
            entries.append({"step":f.index,"tag":self.tag(f.index),"left_s":str(f.left_s),"right_s":str(f.right_s),
                "dt_s":str(f.right_s-f.left_s),"source_sample_s":str(mid),"motion":motion.kind,
                "path_mid_m":motion.position_at(mid),"born":self.definition.element_ids[f.born].tolist(),
                "active_count":int(f.active.sum()),"exposed_count":len(f.convection_faces),
                "laser":sorted((e,k,v) for (e,k),v in f.heat.items()),"beam_balance":f.source_audit["sources"],
                "release_at_right":f.right_s in releases,"face_count":len(self.surfaces(f)),
                "laser_energy_J":f.source_audit["P_FE_applied_total_W"]*float(f.right_s-f.left_s),
                "checkpoint":f.index in self.checkpoints})
        return entries

    def rows(self):
        return self.schedule_rows

    def inputs(self):
        mesh = self.definition
        return {"process":{"nodes":mesh.node_xyz_m.tolist(),"connectivity_1_based":self.conn.tolist(),
                    "mesh_sha256":mesh.fingerprint(),"first_active":mesh.first_active_step.tolist(),
                    "material_ids":mesh.material_ids.tolist(),"material_axes":mesh.axes.tolist(),
                    "face_lifetimes":np.column_stack((self.faces.owner,self.faces.number,self.faces.begin,self.faces.end)).tolist()},
                "settings":self.settings,"materials":self.cards,"substrate_print":self.doc[recipe.KEY],
                "thermal_interface":CONTACT,"clock":self.rows()}


def compiled_decks(case, first=1, last=None):
    end = case.steps if last is None else last
    result = {"model.inp":list(case.solid_deck()),**dict(case.film_assets())}
    for i in range(first,end+1):
        result.update(case.commands(i))
    result["run.inp"] = decks.master_deck([case.tag(i) for i in range(first,end+1)],end,True)+["/EXIT,NOSAVE"]
    return result


def audit_decks(case, commands):
    """Read back the signed surface selections and power from the emitted APDL."""
    catalogue = {}
    high = len(case.conn)+len(case.faces.faces)
    for section,indices in case.film_sections.items():
        name = f"face_group{section}.inp"
        record = commands[name]
        ids = np.asarray([int(line.split(",")[1]) for line in record if line.startswith("EN,")])
        require(np.array_equal(ids,np.asarray(indices)+len(case.conn)+1) and len(record)==3*len(ids),
                "共享薄膜命令组的实体 ID 或载荷数量不符")
        for i,a,b,c in zip(indices,record[0::3],record[1::3],record[2::3],strict=True):
            eid = len(case.conn)+1+i
            fields = a.split(",")
            require(fields[0:2]==["EN",str(eid)] and tuple(map(int,fields[2:]))==case.faces.faces[i].node_ids
                    and b==f"SFE,{eid},1,CONV,0,{num(case.film[0][i])}"
                    and c==f"SFE,{eid},1,CONV,2,{num(case.film[1][i])}",
                    "薄膜的节点连接、对流系数或环境温度错误")
        catalogue[name] = ids
    worst = 0.
    for frame in case.process.intervals:
        i,tag = frame.index,case.tag(frame.index)
        lines = commands[f"film{tag}.inp"]
        require(all(item in lines for item in ("R,2","R,3","TYPE,2","REAL,2")),
                "对流与激光未设置独立 SURF152 实常数")
        film_ids = sorted(int(v) for line in lines if line.startswith("/INPUT,")
                          for v in catalogue[line.split(",")[1]+".inp"])
        laser = {}
        geometry = {}
        for line in lines:
            if line.startswith("SFE,"):
                cmd,eid,face,field,step,q = line.split(",")
                eid = int(eid)
                require(field=="HFLUX" and face=="1" and step=="0" and eid not in laser,
                        "当前热束的 SURF152 面载荷结构不符")
                laser[eid] = float(q)
            if line.startswith("EN,"):
                _,eid,*nodes = line.split(",")
                geometry[int(eid)] = tuple(map(int,nodes))
        ids,indices,nfilm,nlaser,rates = case.surface_values(frame)
        require(np.array_equal(film_ids,ids[:nfilm]) and set(laser)==set(geometry)==set(ids[nfilm:])
                and tuple(laser)==tuple(sorted(laser)),"外露面目录、组加载或激光面拓扑不一致")
        require(all(geometry[eid]==case.faces.faces[idx].node_ids for eid,idx in zip(ids[nfilm:],indices[nfilm:],strict=True)),
                "激光命令中的实际表面连接与编译几何不同")
        values = np.fromiter(laser.values(),dtype=float,count=nlaser)
        require(np.allclose(values,rates,rtol=2e-15,atol=1e-12),"APDL 数字字符串丢失激光热流精度")
        applied = math.fsum(values*case.faces.areas[indices[nfilm:]])
        error = abs(applied-frame.source_audit["P_FE_applied_total_W"])
        require(error<=1e-12,"APDL 实际面热流积分超出离线精度门")
        worst = max(worst,error)
        setup = commands[f"setup{tag}.inp"]
        selected = []
        for line in setup:
            if line.startswith(("ESEL,S,ELEM,","ESEL,A,ELEM,")):
                _,_,_,_,start,last,stride = line.split(",")
                selected.extend(range(int(start),int(last)+1,int(stride)))
        require(np.array_equal(selected,case.definition.element_ids[~frame.active]) and
                setup.index("/CLEAR,NOSTART")<setup.index("/CONFIG,RESUPREC,0") and
                len(setup)-setup[::-1].index("/GOPR")<len(setup),
                "出生选择、双精度或求解诊断的命令顺序不一致")
        require(("SOLVE" in commands[f"solve{tag}.inp"]) and
                any(s.startswith("/COPY,p2rolling,rth,") for s in commands[f"post{tag}.inp"])==(i in case.checkpoints),
                "滚动文件与独立原生检查点的数量不符")
    return {"verified_steps":case.steps,"shared_convection_groups":len(catalogue),
            "maximum_face_power_apdl_roundtrip_abs_W":worst,"checkpoints":list(case.checkpoints)}


def energy_step(case,frame,previous):
    heat = case.physics
    prior_active = case.definition.first_active_step<=frame.index-1
    seed = heat.seed(previous,prior_active,frame)
    result = heat.prepare(frame,previous,seed)(np.zeros(len(case.conn)))
    return result,Ledger(laser_J=result.laser_J,birth_J=result.birth_J,convection_J=result.convection_J,
                         storage_J=result.storage_increment_J)


def reference(case,directory):
    """Stream float64 temperatures to a single signed, random-access file."""
    temp = np.full(case.mesh.node_count,case.start_temperature)
    values = np.lib.format.open_memmap(directory/REFERENCE,mode="w+",dtype="<f8",shape=(case.steps,len(temp)))
    ledger = Ledger()
    residual = equation = 0.
    maximum = -math.inf
    for frame in case.process.intervals:
        accepted,increment = energy_step(case,frame,temp)
        temp = accepted.temperature_K
        case.require_temperature_domain(temp,frame.active)
        values[frame.index-1] = temp
        ledger += increment
        maximum = max(maximum,float(np.max(temp[case.physics.capacity>0])))
        residual = max(residual,abs(increment.residual_J),abs(ledger.residual_J))
        equation = max(equation,case.physics.last_equation_residual_J)
    values.flush()
    return {"source":"INDEPENDENT_INCREMENTAL_CSR_SPARSE_HEX8","physical_steps":case.steps,
            "cumulative_energy_J":asdict(ledger),"peak_K":maximum,"max_energy_residual_J":residual,
            "max_equation_defect_J_L1":equation,"factorizations":case.physics.factorizations}
