"""The production additions to the existing guarded thermal window."""

import math
from contextlib import closing, contextmanager
import time

import numpy as np
import psutil

from ansys_simulation_agent.apdl_platform_phase2.native import TimedMonitor
from ansys_simulation_agent.apdl_platform_phase3.history import require, verified_sha
from ansys_simulation_agent.apdl_platform_phase5_followup.coordinate_identity import coordinate_proof
from ansys_simulation_agent.apdl_platform_phase6.native_model import LIMITS
from ansys_simulation_agent.apdl_platform_smp.evidence import read_json


class Monitor(TimedMonitor):
    peak_job_rss = peak_controller_rss = longest_snapshot_s = 0.

    def snapshot(self):
        start = time.monotonic()
        body = super().snapshot()
        rss = psutil.Process().memory_info().rss
        require(rss <= self.caps["controller_rss_bytes"],"通用生产控制器超过签名 RSS 预算")
        self.peak_job_rss = max(self.peak_job_rss,body["owned_rss_bytes"])
        self.peak_controller_rss = max(self.peak_controller_rss,rss)
        elapsed = time.monotonic()-start
        self.longest_snapshot_s = max(self.longest_snapshot_s,elapsed)
        return body | {"controller_rss_bytes":rss,"resource_snapshot_seconds":elapsed}


@contextmanager
def locked_reference(root,release):
    from windows_path_guard import RootLease
    from ansys_simulation_agent.apdl_platform_smp.evidence import read_handle
    from ansys_simulation_agent.apdl_bpr_r2.reader import protected_input

    from .production_model import REFERENCE,GIB
    from .track_release import read_signed_reference

    path = root/REFERENCE
    with closing(RootLease(root)) as lease, protected_input(lease,path,GIB) as (handle,proof):
        _,digest = read_handle(lease.api,handle,proof.size,retain_bytes=False)
        require(digest==release["files"][str(path)],"原生阶段独立温度参考 SHA 不一致")
        reference = read_signed_reference(root)
        try:
            yield reference
            require(lease.check(path).identity==proof.identity,"使用期间独立参考身份发生变化")
        finally:
            reference["temperature_K"]._mmap.close()


def mesh_proof(model,source,root,pin):
    """Authenticate every original SOLID278 using bulk DPF fields."""
    if source.name=="dpf_startup_check.rth":
        return {}
    path = root/"NATIVE_MESH.json"
    verified_sha(path,pin)
    definition = read_json(path)
    mesh = model.metadata.meshed_region
    by_position = np.asarray(mesh.nodes.scoping.ids,dtype=np.int64)
    coord = mesh.nodes.coordinates_field
    ids = np.array(coord.scoping.ids,dtype=np.int64)
    order = np.argsort(ids)
    expected = np.arange(1,len(definition["nodes"])+1)
    require(np.array_equal(ids[order],expected) and np.array_equal(np.sort(by_position),expected),
            "DPF 热节点身份与原始节点表不符")
    actual = np.array(coord.data,dtype=np.float64)[order]
    proof = coordinate_proof(np.asarray(definition["nodes"],dtype=np.float64),actual)
    field = mesh.elements.connectivities_field
    elements = np.array(field.scoping.ids,dtype=np.int64)
    flat = np.array(field.data,dtype=np.int64).ravel()
    offset = np.array(field.data_pointer,dtype=np.int64)
    require(offset.shape==(len(elements),) and len(offset) and offset[0]==0 and np.all(np.diff(offset)>0),
            "DPF 实体连接位置不完整")
    select = np.flatnonzero((elements>=1)&(elements<=len(definition["connectivity_1_based"])))
    select = select[np.argsort(elements[select])]
    expected_connect = np.asarray(definition["connectivity_1_based"],dtype=np.int64)
    bounds = np.r_[offset,len(flat)]
    require(np.array_equal(elements[select],np.arange(1,len(expected_connect)+1))
            and np.all(np.diff(bounds)[select]==8),"原生实体拓扑缺号或并非 HEX8")
    slots = flat[offset[select,None]+np.arange(8)]
    require(np.all((slots>=0)&(slots<len(by_position))) and np.array_equal(by_position[slots],expected_connect),
            "原生热实体连接未通过全量比较")
    return {"path_process_solid_topology_verified":True,"coordinate_readback":proof,"bulk_solid_connectivity":True}


class SurfaceReadback:
    def surface_integrals(self, monitor, frame, temp):
        model,tag = self.case,self.case.tag(self.step)
        expected,indices,nfilm,nlaser,flux = model.surface_values(frame)
        count = nfilm+nlaser
        ids,ids_pin = self.load_vector(monitor,f"sid{tag}.txt",count,"NATIVE_SURF152_IDENTITIES")
        flow,rate_pin = self.load_vector(monitor,f"flux{tag}.txt",count,"NATIVE_SURF152_HFCTOT")
        area,area_pin = self.load_vector(monitor,f"area{tag}.txt",count,"NATIVE_SURF152_AREA")
        signed_area = model.faces.areas[indices]
        require(np.array_equal(ids,expected) and np.allclose(area,signed_area,rtol=LIMITS["surface_area_relative"],atol=0),
                "实际 SURF152 选择、节点映射或面积与已签表面不同")
        film = indices[:nfilm]
        film_h,ambient = model.film
        rate = np.r_[film_h[film]*(temp[model.faces.nodes[film]].mean(axis=1)-ambient[film]),flux]*signed_area
        error = float(np.max(np.abs(flow-rate),initial=0.))
        require(np.allclose(flow,rate,rtol=LIMITS["surface_rate_relative"],atol=LIMITS["surface_rate_abs_W"]),
                f"实际 SURF152 有符号热流超出已签容差，最大差 {error:.7g} W")
        dt = float(frame.right_s-frame.left_s)
        return (math.fsum(flow[nfilm:])*dt,math.fsum(flow[:nfilm])*dt,
                {"native_heat_rate":rate_pin,"native_area":area_pin,"native_surface_ids":ids_pin,
                 "native_max_rate_error_W":error})


def window(*args):
    from signed_workbench_window import ProcessWindow

    class ProductionWindow(SurfaceReadback, ProcessWindow):
        pass

    return ProductionWindow(*args)
