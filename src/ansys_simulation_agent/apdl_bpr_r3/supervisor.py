"""Keep the R2 handoff and science gates, using the preinitialized DPF session."""

import numpy as np

from ansys_simulation_agent.apdl_bpr_r2.supervisor import BprSupervisor
from ansys_simulation_agent.apdl_platform_smp.surface import need
from ansys_simulation_agent.apdl_platform_smp.surface_run import vector


class ResidentSupervisor(BprSupervisor):
    def __init__(self,case,work,timeline,ack_limit,logs,reader):
        super().__init__(case,work,timeline,ack_limit,logs)
        self.reader = reader
        self.exported_steps = set()

    def read_checkpoint(self,monitor,row,temperature):
        tag = row["tag"]
        rth,db = (self.work/f"check{tag}.{kind}" for kind in ("rth","db"))
        rp = monitor.publish(rth,"CHECKPOINT_RTH")
        dp = monitor.publish(db,"CHECKPOINT_DB")
        native,independent = self.reader.read(rth,rp, nodes=self.case.mesh.node_count,
            elements=len(self.case.conn)+row["face_count"],native_time=float(self.case.dt),deadline=self.deadline,
            database=db,db_pin=dp)
        need(np.array_equal(native.view("<u8"),temperature.view("<u8")),
             "Native RTH and APDL temperature export differ")
        independent.update(APDL_temperature_matches_native_node_by_node=True,physical_step=self.step,
            physical_time_s=row["right_s"],nodes_matching=len(native),
            active_nodes=len(np.unique(self.case.conn[self.current])),active_elements=int(self.current.sum()),
            live_source=self.pre_receipt)
        return {"rth":rp,"db":dp,"readback":independent}

    def accept_post(self,monitor,path,data,pin,row):
        try:
            result = super().accept_post(monitor,path,data,pin,row)
        except Exception:
            # Count a complete native export even if independent readback or
            # science failed. Its data has already arrived in the closed file.
            try:
                vector(data,self.case.mesh.node_count)
                self.exported_steps.add(row["step"])
            except (OSError,ValueError,RuntimeError):
                pass
            raise
        self.exported_steps.add(row["step"])
        return result
