import numpy as np
def present_nodes(mesh,active):
    mask=np.zeros(len(mesh.coordinates_m),dtype=bool)
    mask[mesh.connectivity[active].ravel()]=True
    return mask
