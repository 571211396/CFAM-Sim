import math
import numpy as np
from ansys_simulation_agent.orientation.fiber_path import local_euler_angles_degrees
def local_angles(axes):
    """MAPDL intrinsic Z, X, Y angles, including the gimbal-lock case."""
    radius=math.hypot(axes[0,1],axes[1,1])
    if radius>1e-6:
        return local_euler_angles_degrees(axes)
    beta=math.atan2(axes[2,1],radius)
    if radius<=1e-13:
        # At +/-90 degrees infinitely many pairs are equivalent. Fix the
        # third rotation at zero and recover the first via the global X axis.
        alpha,gamma=math.atan2(axes[1,0],axes[0,0]),0.
    else:
        alpha=math.atan2(-axes[0,1],axes[1,1])
        gamma=math.atan2(-axes[2,0],axes[2,2])
    return tuple(map(math.degrees,(alpha,beta,gamma)))
def wait_gate(name):
 return ['BALLOW=0',f'*DO,BWAIT,1,600',f'/INQUIRE,BEX,EXIST,{name},ok',
  '*IF,BEX,EQ,1,THEN','*EXIT','*ENDIF','/WAIT,0.05','*ENDDO',
  '*IF,BEX,NE,1,THEN','*MSG,FATAL','BATCH_EXTERNAL_GATE_TIMEOUT','*ENDIF',
  f'/INPUT,{name},ok','*IF,BALLOW,NE,1,THEN','*MSG,FATAL','BATCH_EXTERNAL_GATE_REJECTED','*ENDIF']

def marker(name,value):return [f'*CFOPEN,{name},flag','*VWRITE',f"('{value}')",'*CFCLOS']
