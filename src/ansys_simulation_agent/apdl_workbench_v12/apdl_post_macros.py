"""Generate Mechanical APDL 2025 R1 postprocessing inputs from typed data."""

from dataclasses import dataclass
import math

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.orientation import build_mapdl_orientation_field


@dataclass(frozen=True)
class Style:
    edges: bool = True
    deform: float | None = None
    limits: tuple[float,float] | None = None
    view: tuple[float,float,float] = (1.,-2.,3.)

    def __post_init__(self):
        require(len(self.view) == 3 and all(math.isfinite(x) for x in self.view) and any(self.view),"Invalid view direction")
        require(self.deform is None or math.isfinite(self.deform) and self.deform >= 0,"Invalid deformation scale")
        require(self.limits is None or len(self.limits) == 2 and all(math.isfinite(x) for x in self.limits)
                and self.limits[0] < self.limits[1],"Invalid contour limits")

    def commands(self, structural):
        yield "/GRAPHICS,FULL"
        yield "/VIEW,1,"+",".join(map(num,self.view))
        yield "/VUP,1,Z"
        yield "/RGB,INDEX,100,100,100,0"
        yield "/RGB,INDEX,0,0,0,15"
        yield f"/EDGE,1,{1 if self.edges else 0}"
        yield "/GFILE,1600"
        if structural and self.deform is not None:
            yield f"/DSCALE,1,{num(self.deform) if self.deform else 'OFF'}"
        if self.limits is not None:
            low,high = map(num,self.limits)
            yield f"/CONTOUR,1,9,{low},,{high}"


def num(x):
    require(math.isfinite(float(x)),"Nonfinite APDL input")
    return f"{float(x):.17g}"


def macro(directory,name,commands):
    p = directory/(name if "." in name else name+".mac")
    with p.open("x",encoding="ascii",newline="\n") as file:
        for line in commands:
            require("\r" not in line and "\n" not in line and len(line) <= 240,"Invalid APDL command record")
            file.write(line+"\n")
    return p


def spans(values):
    ordered = sorted(set(map(int,values)))
    if ordered:
        left = right = ordered[0]
        for value in ordered[1:]:
            if value > right+1:
                yield left,right
                left = value
            right = value
        yield left,right


def select(ids):
    yield "ESEL,NONE"
    for a,b in spans(ids):
        yield f"ESEL,A,ELEM,,{a},{b}"
    yield "NSLE,S,ALL"


def geometry(frame, structural):
    yield "/PREP7"
    yield "/UNITS,SI"
    yield f"ET,1,{185 if structural else 278}"
    yield "TYPE,1"
    orient = build_mapdl_orientation_field(frame.axes)
    yield from orient.commands
    for node,xyz in zip(frame.node_ids,frame.xyz_m,strict=True):
        yield f"N,{node},"+",".join(map(num,xyz))
    prior_mat = prior_axis = None
    for eid,m,axis,conn in zip(frame.element_ids,frame.materials,orient.coordinate_ids,frame.cells,strict=True):
        if m != prior_mat:
            yield f"MAT,{m}"
            prior_mat = m
        if axis != prior_axis:
            yield f"ESYS,{axis}"
            prior_axis = axis
        yield f"EN,{eid},"+",".join(map(str,frame.node_ids[conn]))
    yield from ("ESYS,0","CSYS,0","FINISH")


def title(text):
    text = str(text).encode("ascii","replace").decode()
    return "/TITLE,"+text.replace(","," ").replace("$"," ").replace("!"," ").replace("'", "")[:70]


def print_numbers(name, rows):
    yield f"*CFOPEN,{name},txt"
    for fields in rows:
        count = len(fields)
        yield "*VWRITE,"+",".join(fields)
        yield f"({count}E25.16)"
    yield "*CFCLOS"


def audit_native(pair, samples):
    yield "RSYS,0"
    yield from ("*GET,WBLS,ACTIVE,0,SET,LSTP","*GET,WBSB,ACTIVE,0,SET,SBST",
                "*GET,WBTIME,ACTIVE,0,SET,TIME","*GET,WBN,NODE,0,COUNT","*GET,WBE,ELEM,0,COUNT")
    if pair.extension == "rst":
        yield "ETABLE,WBSXX,S,X"
        yield "ETABLE,WBEXX,EPEL,X"
    lines = [["WBLS","WBSB","WBTIME","WBN","WBE"]]
    # Reuse scalar names but write each row immediately after its GET operations.
    yield from print_numbers("wb_set",lines)
    yield "*CFOPEN,wb_native_values,txt"
    for key,ident in samples:
        if key == "temperature":
            yield f"*GET,WBVAL,NODE,{ident},TEMP"
        elif key in {"SXX","elastic_XX"}:
            yield f"*GET,WBVAL,ELEM,{ident},ETAB,{'WBSXX' if key == 'SXX' else 'WBEXX'}"
        else:
            axis = {"Ux":"X","Uy":"Y","Uz":"Z"}[key]
            yield f"*GET,WBVAL,NODE,{ident},U,{axis}"
        yield "*VWRITE,WBVAL"
        yield "(E25.16)"
    yield "*CFCLOS"


NATIVE_THERMAL = {"temperature":("temperature","PLNSOL,TEMP","K"), "native_tg":("thermal gradient","PLNSOL,TG,SUM","K/m"),
                  "native_tf":("conductive heat flux","PLNSOL,TF,SUM","W/m^2")}
NATIVE_STRESS = {"U":("displacement magnitude","PLNSOL,U,SUM","m"),"deformed":("deformed shape","PLDISP,2","m"),
                 "S1":("first principal stress","PLNSOL,S,1","Pa"),
                 "S2":("second principal stress","PLNSOL,S,2","Pa"),
                 "S3":("third principal stress","PLNSOL,S,3","Pa")}
for _axis,_component in (("XX","X"),("YY","Y"),("ZZ","Z"),("XY","XY"),("YZ","YZ"),("XZ","XZ")):
    NATIVE_STRESS[f"S{_axis}"] = (f"global stress {_axis}",f"PLNSOL,S,{_component}","Pa")
    NATIVE_STRESS[f"elastic_{_axis}"] = (f"global elastic strain {_axis}",f"PLNSOL,EPEL,{_component}","1")
for _axis in ("X","Y","Z"):
    NATIVE_STRESS[f"U{_axis.lower()}"] = (f"global displacement {_axis}",f"PLNSOL,U,{_axis}","m")


PALETTE = ("BMAG","BLUE","CBLU","CYAN","GCYA","GREE","YGRE","YELL","ORAN","RED")


def bins(ids, values, limits):
    low,high = limits or (float(min(values)),float(max(values)))
    bounds = np.linspace(low,high,len(PALETTE)+1)
    index = np.searchsorted(bounds[1:-1],values,side="right") if high > low else np.zeros(len(values),dtype=int)
    for i,color in enumerate(PALETTE):
        selected = ids[index == i]
        if len(selected):
            yield color, selected, float(bounds[i]),float(bounds[i+1])


def color_display(ids,values,limits):
    # Element colors preserve original material numbers, connectivity and axes.
    for color,items,_,_ in bins(ids,values,limits):
        for a,b in spans(items):
            yield f"/COLOR,ELEM,{color},{a},{b}"


def element_table(host_exists,ids,values):
    require(host_exists,"An in-memory result set is required for the external ETABLE overlay")
    yield "/POST1"
    yield "/GRAPHICS,FULL"
    yield "ETABLE,WBSTATE,CENT,X"
    yield "*SET,WBROW"
    yield "*DIM,WBROW,ARRAY,1"
    for eid,value in zip(ids,values,strict=True):
        yield f"WBROW(1)={num(value)}"
        yield "*VLEN,1"
        yield f"*VPUT,WBROW(1),ELEM,{eid},ETAB,WBSTATE"
    # Read back each selected element's displayed value by its original ID.
    yield "*CFOPEN,wb_external_values,txt"
    for eid in ids:
        yield f"*GET,WBVAL,ELEM,{eid},ETAB,WBSTATE"
        yield "*VWRITE,WBVAL"
        yield "(E25.16)"
    yield "*CFCLOS"


def export_commands(extension):
    for option in (("/SHOW,PNG","PNGR,COMP,ON,6") if extension == "png" else ("/SHOW,TIFF","TIFF,DEFAULT")):
        yield option
    yield "/REPLOT"
    yield "/SHOW,CLOSE"


def section_commands(axis,point):
    direction = np.eye(3)[axis]
    coord = np.zeros(3)
    coord[axis] = point
    u = np.eye(3)[(axis+1)%3]
    v = np.eye(3)[(axis+2)%3]
    targets = np.r_[coord,coord+u,coord+v]
    yield "WPLANE,1,"+",".join(map(num,targets))
    yield "/CPLANE,1"
    yield "/TYPE,1,5"
    yield "/VIEW,1,"+",".join(map(num,direction))
    yield "/REPLOT"
