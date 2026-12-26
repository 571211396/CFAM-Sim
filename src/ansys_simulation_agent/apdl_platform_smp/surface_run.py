from contextlib import chdir

from io import BytesIO

import math

import time

import numpy as np

from .evidence import read_closed, write_json

from .surface import need, num, save_lines

def vector(raw, count):
    values = np.loadtxt(BytesIO(raw),dtype=np.float64,comments=None,ndmin=1)
    need(values.shape==(count,) and np.all(np.isfinite(values)), "Incomplete or nonfinite native vector")
    need(sum(bool(row.strip()) for row in raw.splitlines())==count, "Unexpected native vector rows")
    return values

def nodal_result(path, count, dt):
    """Independent, offline binary readback. Native local time resets each step."""
    from ansys.mapdl.reader import read_binary

    with chdir(path.parent):
        result=read_binary(path.name)
        ids,temperature=result.nodal_temperature(0)
        need(result.nsets==1 and np.allclose(result.time_values,[dt],rtol=0,atol=4*math.ulp(dt)),
             "The native RTH does not describe this local increment")
    temperature=np.asarray(temperature,dtype=np.float64).reshape(-1)
    need(np.array_equal(ids,np.arange(1,count+1)) and temperature.shape==(count,) and np.isfinite(temperature).all(),
         "Native RTH node identity or values are invalid")
    return temperature

class SurfaceSupervisor:
    def __init__(self, case, work, timeline, ack_limit):
        self.case,self.work,self.rows,self.limit=case,work,timeline,ack_limit
        need(len(timeline)==case.steps==ack_limit.max_steps,"Case, ACK and compiled clocks differ")
        self.step=1
        self.phase="PRE"
        self.receipts=[]
        self.previous=np.full(case.mesh.node_count,case.initial)
        self.before=case.active(0).ravel()
        self.mass=float(case.card.rho.values_SI[0])*case.volumes
        self.knots=np.asarray(case.card.cp.temperatures_K,dtype=float)
        self.cp=np.asarray(case.card.cp.values_SI,dtype=float)
        self.slopes=np.diff(self.cp)/np.diff(self.knots)
        self.primitive=np.r_[0.,np.cumsum(np.diff(self.knots)*(self.cp[:-1]+self.cp[1:])/2)]
        self.source_J=0.
        self.birth_J=0.
        self.convection_J=0.
        self.capacity_J=0.
        self.strict_science=True
        self.marker_identities={}
        self.film=None
        self.deadline=None

    def integral(self, temp):
        i=np.clip(np.searchsorted(self.knots,temp,side="right")-1,0,len(self.knots)-2)
        x=temp-self.knots[i]
        return self.primitive[i]+self.cp[i]*x+.5*self.slopes[i]*x*x

    def publish_seed(self, monitor):
        row=self.rows[self.step-1]
        tag=row["tag"]
        need(row["step"]==self.step and tag==self.case.tag(self.step),"Compiled increment identity changed")
        self.current=self.case.active(row["columns"]).ravel()
        self.seed=self.previous.copy()
        existing=np.unique(self.case.conn[self.before])
        new_elements=self.current&~self.before
        new_nodes=np.setdiff1d(np.unique(self.case.conn[new_elements]),existing,assume_unique=True)
        self.seed[new_nodes-1]=self.case.birth
        need(np.array_equal(self.seed[existing-1],self.previous[existing-1]),"Old active temperature changed at birth")
        self.new_nodes=new_nodes
        for name,lines in ((f"tunif{tag}.inp",[f"TUNIF,{num(self.seed.mean())}"]),
                           (f"seed{tag}.inp",(f"IC,{i},TEMP,{num(v)}" for i,v in enumerate(self.seed,1)))):
            p=self.work/name
            save_lines(p,lines)
            monitor.publish(p,"ACTUAL_INCREMENT_INITIAL_FIELD")

    def source_and_energy(self,row,temp):
        case=self.case
        nodes=np.unique(case.conn[self.current])-1
        selected=temp[nodes]
        need(np.min(selected)>=self.knots[0] and np.max(selected)<=self.knots[-1],"Material table range exceeded")
        from ansys_simulation_agent.materials import ExtrapolationPolicy, assess_temperature_range
        diag=assess_temperature_range(case.card,float(selected.min()),float(selected.max()),
                                      policy=ExtrapolationPolicy.FORBID)
        need(diag.passed,"Native temperatures exceed a declared thermal material table")
        centroid=np.mean(temp[case.conn-1],axis=1)
        seed_centroid=np.mean(self.seed[case.conn-1],axis=1)
        reference=self.integral(case.initial)
        new=self.current&~self.before
        birth=float(np.dot(self.mass[new],self.integral(seed_centroid[new])-reference))
        stored=float(np.dot(self.mass[self.current],self.integral(centroid[self.current])-reference))
        if self.film is None or self.film[0]!=row["columns"]:
            _,_,faces=case.faces(case.active(row["columns"]))
            xyz=case.mesh.node_coordinates_m[faces-1]
            area=np.linalg.norm(np.cross(xyz[:,1]-xyz[:,0],xyz[:,3]-xyz[:,0]),axis=1)
            self.film=(row["columns"],faces-1,area)
        _,faces,area=self.film
        dt=float(case.dt)
        supplied=math.fsum(s["applied_W"] for s in row["beams"])*dt
        convection=case.h*float(np.dot(area,temp[faces].mean(axis=1)-case.ambient))*dt
        capacity=float(np.dot(self.mass[self.current],
                               np.interp(centroid[self.current],self.knots,self.cp)
                               *(centroid[self.current]-seed_centroid[self.current])))
        self.source_J+=supplied
        self.birth_J+=birth
        self.convection_J+=convection
        self.capacity_J+=capacity
        denom=self.source_J+self.birth_J
        physical=stored-self.source_J-self.birth_J+self.convection_J
        relative=abs(physical)/denom if denom>0 else (0. if physical==0. else math.inf)
        if not np.isfinite(relative):
            raise ValueError("Frozen energy denominator is zero or invalid for a nonzero imbalance")
        self.strict_science=self.strict_science and relative<=case.energy_limit
        r1=[]
        for ids in case.roi_nodes(self.step,row["columns"]):
            r1.append(float(temp[ids-1].max()-273.15) if len(ids) else None)
        x,_=case.beam_center(self.step,case.roi_source)
        imax=nodes[np.argmax(selected)]
        return {"step":self.step,"physical_time_s":row["right_s"],"source_sample_s":float(case.sample(self.step,case.heat_phase)),
                "max_temperature_C":float(temp[imax]-273.15),"max_xyz_m":case.mesh.node_coordinates_m[imax].tolist(),
                "active_elements":int(self.current.sum()),"birth_elements":int(new.sum()),
                "new_node_ids":self.new_nodes.tolist(),"actual_live":True,
                "beam_face_integrals":row["beams"],"beam_evidence":"SHA_VERIFIED_SFE_INPUT_AND_NATIVE_MESH_RESULT",
                "source_J":supplied,"source_cumulative_J":self.source_J,"birth_J":birth,"birth_cumulative_J":self.birth_J,
                "theta1_convection_J":convection,"theta1_convection_cumulative_J":self.convection_J,
                "centroid_sensible_enthalpy_J":stored,"physical_enthalpy_residual_J":physical,
                "physical_enthalpy_denominator_J":denom,"physical_enthalpy_relative":relative,
                "physical_enthalpy_limit":case.energy_limit,"physical_enthalpy_pass":relative<=case.energy_limit,
                "endpoint_Cp_capacity_balance_diagnostic_J":self.capacity_J-self.source_J+self.convection_J,
                "roi_max_C":r1,"quasi_steady":bool(case.roi_window[0]<=x<=case.roi_window[1])}

    def finish_science(self):
        need(len(self.receipts)==self.case.steps,"Final scientific assessment requires the full physical timeline")
        on_window=[r["roi_max_C"] for r in self.receipts if r["quasi_steady"]]
        report={"steps":len(self.receipts),"computed_roi_median_C":None,
                "max_centroid_residual":max(r["physical_enthalpy_relative"] for r in self.receipts),
                "max_temperature_C":max(r["max_temperature_C"] for r in self.receipts),
                "cumulative_enthalpy_gate":self.strict_science}
        options=self.case.data["roi"]
        if "acceptance" in options:
            need(on_window and not any(any(v is None for v in row) for row in on_window),
                 "The calibration ROI is absent in the configured physical window")
            results=np.asarray(on_window)
            nominal,tolerance=(options["acceptance"][k] for k in ("nominal_C","tolerance_C"))
            lower,upper=options["acceptance"]["original_band_C"]
            median=float(np.median(results[:,0]))
            plateau=float(np.max(np.ptp(results,axis=1)))
            band=float(np.mean((results[:,0]>=lower)&(results[:,0]<=upper)))
            passed=abs(median-nominal)<=tolerance and band>0.
            passed=passed and plateau<=options["acceptance"]["radius_plateau_max_C"]
            self.strict_science=self.strict_science and passed
            report.update(computed_roi_median_C=median,roi_samples=len(results),max_radius_difference_C=plateau,
                          fraction_inside_experimental_band=band,
                          frozen_calibration_gate=passed)
        return report

    def poll(self, monitor):
        from atomic_ack import publish_ack

        monitor.check()
        if self.step==self.case.steps+1:
            return True
        row=self.rows[self.step-1]
        tag=row["tag"]
        now=time.monotonic()
        if self.deadline is None:
            # Includes solving, database save and all of the bounded export.
            self.deadline=now+self.case.resources["gate_seconds"]
        marker=self.work/f"{self.phase.lower()}{tag}.flag"
        if now>self.deadline:
            raise RuntimeError(f"Native step stalled before {self.phase} {tag}")
        if not marker.exists():
            return False
        marker_bytes,proof=read_closed(marker,self.work,publication=f"{self.phase}_READY_{tag}")
        old=self.marker_identities.setdefault(marker,proof["identity"])
        need(old==proof["identity"],"Published stage marker was replaced")
        if marker_bytes is None:
            return False
        phase=self.phase
        peer=self.work/(f"live{tag}.txt" if phase=="PRE" else f"t{tag}.txt")
        data,pin=read_closed(peer,self.work)
        if phase=="PRE":
            live=vector(data,len(self.case.conn))
            need(np.isin(live,[-1.,1.]).all() and np.array_equal(live==1.,self.current),
                 "Native LIVE vector disagrees with the signed boundary state")
            monitor.publish(peer,"NATIVE_PRE_LIVE",pin["sha256"],pin["identity"])
        else:
            temperature=vector(data,self.case.mesh.node_count)
            # The independent reader cannot publish an archive until the known
            # checkpoint copy is closed and individually SHA-pinned.
            if row["checkpoint"] or self.step==1:
                rth=self.work/f"check{tag}.rth"
                dp=monitor.publish(rth,"CHECKPOINT_RTH")
                db=monitor.publish(self.work/f"check{tag}.db","CHECKPOINT_DB")
                native=nodal_result(rth,self.case.mesh.node_count,float(self.case.dt))
                need(np.array_equal(native,temperature),"Native RTH and APDL temperature export differ")
                self.checkpoint={"rth":dp,"db":db,"readback":"BINARY_NATIVE_AND_APDL_NODE_VALUES_MATCH"}
            else:
                self.checkpoint=None
            thermal=self.source_and_energy(row,temperature)
            monitor.publish(peer,"NATIVE_POST_TEMPERATURE",pin["sha256"],pin["identity"])
            field=self.work/f"field{tag}.npz"
            with field.open("xb") as stream:
                np.savez_compressed(stream,temperature_K=temperature,seed_K=self.seed,active=self.current,
                                    physical_time_s=row["right_s"],interval_left_s=row["left_s"],
                                    source_sample_time_s=thermal["source_sample_s"])
            index=monitor.publish(field,"PUBLISHED_SCIENTIFIC_EVIDENCE")
            ledger=self.work/f"dual{tag}.json"
            write_json(ledger,{**thermal,"checkpoint":self.checkpoint,"field_sha256":index["sha256"]})
            monitor.publish(ledger,"PUBLISHED_SCIENTIFIC_EVIDENCE")
            self.receipts.append(thermal)
            self.previous,self.before=temperature,self.current
            if self.step<self.case.steps:
                self.step+=1
                try:
                    self.publish_seed(monitor)
                finally:
                    self.step-=1
            if not thermal["physical_enthalpy_pass"]:
                raise RuntimeError(f"Frozen cumulative centroid enthalpy gate failed at step {tag}")
        monitor.publish(marker,f"NATIVE_{phase}_MARKER",proof["sha256"],proof["identity"])
        publish_ack(self.work,self.step,phase,monitor,case_limit=self.limit)
        self.deadline=None
        if phase=="PRE":
            self.phase="POST"
        else:
            self.step+=1
            self.phase="PRE"
        return self.step==self.case.steps+1
