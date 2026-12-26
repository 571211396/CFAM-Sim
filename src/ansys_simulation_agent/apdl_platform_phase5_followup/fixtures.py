"""Common SI geometry and material definitions for the synthetic closeout tests."""

from itertools import product

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import Mesh
from ansys_simulation_agent.apdl_platform_phase5.material import Card, Library


HEX_CORNERS = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
               (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))


def box_mesh(x, y, z, layers):
    """Order cells by layer, then x and y. Layers hold (material, region, birth step)."""
    nx, ny, nz = len(x), len(y), len(z)
    if min(nx,ny,nz) < 2 or len(layers) != nz - 1:
        raise ValueError("Each thickness band requires a material, region and exact birth index")
    ijk = list(product(range(nx), range(ny), range(nz)))
    coords = np.array([[x[i], y[j], z[k]] for i, j, k in ijk])
    node = {indices: i for i, indices in enumerate(ijk)}
    cells, volume, material, region, birth = [], [], [], [], []
    for k, (mid, name, step) in enumerate(layers):
        for i, j in product(range(nx - 1), range(ny - 1)):
            cells.append([node[i+a, j+b, k+c] for a, b, c in HEX_CORNERS])
            volume.append((x[i+1]-x[i]) * (y[j+1]-y[j]) * (z[k+1]-z[k]))
            material.append(mid)
            region.append(name)
            birth.append(step)
    return Mesh(np.arange(1, len(coords)+1), coords, np.arange(1, len(cells)+1), np.asarray(cells),
                np.asarray(material), np.asarray(region), np.repeat(np.eye(3)[None], len(cells), axis=0),
                np.asarray(volume), np.asarray(birth))


def axial_gauge(length, width, *, locked=False):
    """Six rigid modes, with optional zero axial displacement on both ends."""
    base = (
        {"point_m": [0., 0., 0.], "dofs": ["UY", "UZ"] if locked else ["UX", "UY", "UZ"]},
        {"point_m": [length, 0., 0.], "dofs": ["UY", "UZ"]},
        {"point_m": [0., width, 0.], "dofs": ["UZ"]},
    )
    if locked:
        return ({"face": "xmin", "dofs": ["UX"]}, {"face": "xmax", "dofs": ["UX"]}) + base
    return base


def axial_card(name, compliances, cte, shrink, gel):
    """Zero Poisson coupling and axial eigenstrain for an independent bar/beam reference."""
    # Rows follow T, then alpha. A convex interpolation of compliance preserves SPD.
    return Card.parse(name, {
        "classification": "SYNTHETIC_BENCHMARK", "source": "analytic axial benchmark",
        "symmetry": "orthotropic", "temperature_range_K": [285., 370.], "alpha_range": [0., 1.],
        "reference_K": 300., "reference_alpha": 0.2, "initial_reference": "ACCEPTED_INITIAL_STATE",
        "gel_alpha": gel, "elastic_temperature_K": [285., 370.], "elastic_alpha": [0., 1.],
        "elastic": [{"E_xyz_Pa": [1/value, 2e9, 2e9], "nu12_23_13": [0., 0., 0.],
                     "G12_23_13_Pa": [1e9, 1e9, 1e9]} for value in compliances],
        "thermal": {"definition": "INSTANTANEOUS", "temperature_K": [300.],
                    "directional_1_K": [[cte, 0., 0.]]},
        "chemical": {"definition": "DIRECTIONAL_LINEAR_FRACTION", "alpha": [0., 1.],
                     "cumulative_positive_fraction": [[0., 0., 0.], [shrink, 0., 0.]]},
    })


def material_library(identity, *cards):
    return Library({card.name: card for card in cards}, {(i+1, "*"): card.name for i, card in enumerate(cards)},
                   identity)
