"""Query only defined body loads and leave the fresh unassigned set unloaded."""

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_platform_phase4.supervisor import CoupledWindow
from ansys_simulation_agent.apdl_platform_smp.surface import save_lines


def checked_readback(commands, tag):
    lines = list(commands)
    source = f"/INPUT,hgen{tag},inp"
    query = "*GET,P4HG(P4E),ELEM,P4E,HGEN"
    require(lines.count(source) == lines.count(query) == 1,
            "Expected a single sealed HGEN input and a single readback operation")
    lines.insert(lines.index(source)+1, f"/INPUT,hmask{tag},inp")
    index = lines.index(query)
    # The zero for an unassigned entry describes the set cleared by BFEDELE.
    # A failed query of an assigned entry must remain visibly invalid.
    lines[index:index+1] = ["*IF,P4HAS(P4E),EQ,1,THEN", "P4HG(P4E)=-1", query, "*ENDIF"]
    return lines


def mask_input(mesh, energy_density):
    ids = mesh.element_ids
    require(np.array_equal(ids, np.arange(1,len(ids)+1)) and energy_density.shape == ids.shape,
            "HGEN readback mask must follow contiguous native element IDs")
    return (f"*DIM,P4HAS,ARRAY,{len(ids)}",
            *(f"P4HAS({int(ids[i])})=1" for i in np.flatnonzero(energy_density)))


class MaskedCoupledWindow(CoupledWindow):
    def publish_seed(self, monitor):
        super().publish_seed(monitor)
        if self.step <= self.last:
            definition = self.prepared if self.pending is None else self.next_prepared
            _, _, requested, _ = definition
            path = self.work/f"hmask{self.case.tag(self.step)}.inp"
            save_lines(path, mask_input(self.coupler.points.mesh, requested))
            monitor.publish(path, "SIGNED_DEFINED_HGEN_READBACK_MASK")
