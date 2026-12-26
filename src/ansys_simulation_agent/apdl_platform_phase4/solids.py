"""Production SurfaceCase and nonlayered SOLID278 HGEN adapter."""

import math

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import Mesh, require
from ansys_simulation_agent.apdl_platform_smp.surface import num, vector_file


def surface_mesh(model):
    n, m = model.mesh.node_count, len(model.conn)
    columns = [model.columns(i) for i in range(model.steps+1)]
    require(np.all(np.diff(columns) >= 0), "A monotone production birth schedule is required")
    birth = np.zeros(model.ids.shape, dtype=np.int64)
    birth[model.nbase:] = np.searchsorted(columns, np.arange(1, model.nx + 1))
    first = birth.ravel()
    region = np.where(first == 0, model.data["geometry"]["base_role"], "deposit")
    return Mesh(np.arange(1, n+1), model.mesh.node_coordinates_m, np.arange(1, m+1), model.conn-1,
                np.ones(m, dtype=np.int64), region, np.broadcast_to(model.axes, (m, 3, 3)),
                model.volumes, first)


def hgen_input(mesh, active, hgen):
    require(np.asarray(hgen).shape == mesh.element_ids.shape and active.shape == hgen.shape
            and (hgen >= 0).all() and np.isfinite(hgen).all() and not hgen[~active].any(),
            "HGEN input must be nonnegative, finite and zero on inactive solids")
    # An explicit reference on slot I gives a uniform SOLID278 (KEYOPT(3)=0)
    # load per the Element Reference. Clear any prior HGEN only on this type.
    commands = ("ESEL,S,TYPE,,1", "BFEDELE,ALL,HGEN", "ALLSEL,ALL")
    return (*commands, *(f"BFE,{int(mesh.element_ids[k])},HGEN,1,{num(hgen[k])}"
                        for k in np.flatnonzero(hgen)))


def native_hgen_export(tag, mesh):
    n = len(mesh.element_ids)
    require(np.array_equal(mesh.element_ids, np.arange(1, n+1)),
            "The production solid readback ordinals require contiguous original solid IDs")
    return ("/NOPR", f"/INPUT,hgen{tag},inp", "ESEL,S,TYPE,,1",
            f"*DIM,P4HG,ARRAY,{n}", f"*DIM,P4VOL,ARRAY,{n}",
            f"*DO,P4E,1,{n}", "*GET,P4HG(P4E),ELEM,P4E,HGEN",
            "*GET,P4VOL(P4E),ELEM,P4E,VOLU", "*ENDDO", "/GOPR",
            *vector_file("nhgen"+tag, "P4HG", n), *vector_file("nvol"+tag, "P4VOL", n), "ALLSEL,ALL")


def load_energy_from_commands(commands, mesh, dt):
    """Independent offline round trip through the serialized APDL load deck."""
    energy = 0.
    replace = {}
    lookup = {int(value): i for i, value in enumerate(mesh.element_ids)}
    for command in commands:
        if command.startswith("BFE,"):
            verb, element, label, slot, rate = command.split(",")
            k = lookup[int(element)]
            q = float(rate)
            require(verb == "BFE" and label == "HGEN" and slot == "1" and math.isfinite(q) and q > 0
                    and k not in replace, "Unexpected or duplicate APDL HGEN command")
            replace[k] = q
    energy = math.fsum(value * mesh.volume_m3[k] * dt for k, value in replace.items())
    return replace, energy
