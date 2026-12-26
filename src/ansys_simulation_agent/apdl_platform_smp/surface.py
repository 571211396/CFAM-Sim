"""Compile a conforming straight-track thermal model with face-average loads."""

from dataclasses import dataclass
from fractions import Fraction
import math
from pathlib import Path
import re
import tomllib

import numpy as np

from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.deposition.surface import _FACE_LOCAL_NODES
from ansys_simulation_agent.laser_source.exposed_mapping import gaussian_face_fraction
from ansys_simulation_agent.materials import generate_mapdl_material_commands, load_material
from ansys_simulation_agent.models import StructuredThermalBlock
from ansys_simulation_agent.orientation import build_mapdl_orientation_field


def need(test, reason):
    if not test:
        raise ValueError(reason)


def exact(value):
    need(type(value) in (str, int, float), f"Expected a rational number: {value!r}")
    return Fraction(str(value))


def finite(value, minimum=0.0):
    need(type(value) in (int, float) and math.isfinite(value) and value >= minimum,
         f"Invalid numeric input: {value!r}")
    return float(value)


def positive_int(value):
    need(type(value) is int and value > 0, f"Expected a positive integer: {value!r}")
    return value


def load_config(path):
    return tomllib.loads(Path(path).read_text(encoding="utf-8"))


def num(value):
    return f"{float(value):.16g}"


def save_lines(path, lines):
    with Path(path).open("x", encoding="ascii", newline="\n") as stream:
        stream.writelines(line + "\n" for line in lines)


def aperture(left, right, bottom, top, x, y, radius, cutoff):
    return gaussian_face_fraction((left, right, bottom, top), (x, y), radius, cutoff)


@dataclass(frozen=True)
class Source:
    name: str
    start: Fraction
    stop: Fraction
    dx: Fraction
    dy: Fraction
    radius: float
    cutoff: float
    effective: float


class SurfaceCase:
    strategy = "structured_surface_rebuild"

    def __init__(self, config, *, material_snapshot=None):
        self.config = project_path(config)
        data = self.data = load_config(self.config)
        allowed={"case","geometry","mesh","process","materials","thermal","source","roi","output","resources","reference"}
        need(data.keys()<=allowed, f"Unsupported inputs for the face-average strategy: {sorted(data.keys()-allowed)}")
        info, g, m, p = (data[key] for key in ("case", "geometry", "mesh", "process"))
        self.id = info["id"]
        need(isinstance(self.id, str) and re.fullmatch("[a-z][a-z0-9_]{1,63}", self.id),
             "Use a lowercase case ID with up to 64 characters")
        need(info["kind"] in {"calibration", "validation"}
             and info["units"] == "mm_s_K__materials_SI", "Declare the study role and units")
        need(p["strategy"] == self.strategy, "Unsupported thermal discretization")
        need(g["base_role"] in {"previous_track", "substrate"}, "Declare the initial material region")
        self.nx, self.ny, self.nbase, self.nnew = (
            positive_int(m[k]) for k in ("nx", "ny", "base_layers", "deposit_layers"))
        self.length, self.width, self.base, self.height, self.x0, self.y0 = (
            exact(g[k]) / 1000 for k in
            ("length_mm", "width_mm", "base_thickness_mm", "deposit_thickness_mm", "x_min_mm", "y_min_mm"))
        need(min(self.length, self.width, self.base, self.height) > 0, "Nonpositive physical dimensions")
        self.dt, self.print_time, self.cooling = (exact(p[k]) for k in ("dt_s", "print_s", "cooling_s"))
        self.speed = exact(p["velocity_mm_s"]) / 1000
        need(self.dt > 0 and self.print_time > 0 and self.cooling >= 0 and self.speed > 0
             and self.speed * self.print_time == self.length, "Clock and straight toolpath are inconsistent")
        total = (self.print_time + self.cooling) / self.dt
        need(total.denominator == 1 and (self.print_time / self.dt).denominator == 1,
             "Printing and cooling must be exact multiples of dt")
        self.steps = positive_int(total.numerator)
        self.birth_phase, self.heat_phase = (p[k] for k in ("birth_sample", "heat_sample"))
        need({self.birth_phase, self.heat_phase} <= {"LEFT", "RIGHT"},
             "Birth and heat sampling must each select LEFT or RIGHT")
        self.birth_rule = p["birth_criterion"]
        need(self.birth_rule in {"CENTROID", "TRAILING_EDGE"}, "Unsupported birth criterion")
        self.survival = finite(p["estif"])
        need(0 < self.survival <= 1, "ESTIF must be in (0, 1]")
        thermal = data["thermal"]
        need(thermal.keys()=={"initial_K","birth_K","ambient_K","convection_W_m2K","cumulative_enthalpy_limit"},
             "This route accepts SURF152 convection and a single declared ambient temperature")
        self.initial, self.birth, self.ambient, self.h = (
            finite(thermal[k]) for k in ("initial_K", "birth_K", "ambient_K", "convection_W_m2K"))
        self.energy_limit = finite(thermal["cumulative_enthalpy_limit"])
        need(0 < self.energy_limit < 1 and min(self.initial, self.birth, self.ambient) > 0,
             "Invalid thermal inputs")
        need(data["materials"]["base_card"] == data["materials"]["deposit_card"],
             "This surface strategy currently requires one equivalent material for both aligned regions")
        self.material_path = project_path(material_snapshot or self.config.parent / data["materials"]["base_card"])
        self.card = load_material(self.material_path)
        need(self.card.rho and len(set(self.card.rho.values_SI)) == 1
             and self.card.cp and self.card.cp.temperatures_K is not None,
             "The frozen centroid energy method needs constant density and tabulated heat capacity")
        axes = np.asarray(data["materials"]["axes"], dtype=float)
        need(axes.shape == (3, 3) and np.allclose(axes.T @ axes, np.eye(3), atol=1e-10, rtol=0)
             and np.isclose(np.linalg.det(axes), 1., atol=1e-10, rtol=0), "Invalid material axes")
        self.axes = axes
        self.sources = [self.read_source(raw) for raw in data.get("source", [])]
        need(len(set(s.name for s in self.sources)) == len(self.sources), "Duplicate source identity")
        self.checkpoints = {self.as_step(v) for v in data["output"]["checkpoint_times_s"]}
        need(self.steps in self.checkpoints, "The final physical endpoint must be a checkpoint")
        roi = data["roi"]
        self.roi_source = next((s for s in self.sources if s.name == roi["source"]), None)
        need(self.roi_source is not None, "Moving ROI source is absent")
        self.roi_radii = tuple(float(exact(r) / 1000) for r in roi["radii_mm"])
        self.roi_window = tuple(exact(x) / 1000 for x in roi["x_window_mm"])
        need(self.roi_radii and min(self.roi_radii) > 0 and len(self.roi_window) == 2
             and self.x0 <= self.roi_window[0] <= self.roi_window[1] <= self.x0+self.length,
             "Invalid moving ROI")
        resources = data["resources"]
        self.resources = {key: positive_int(resources[key]) for key in (
            "wall_seconds", "working_bytes", "owned_rss_bytes", "startup_ram_bytes", "startup_disk_bytes",
            "job_commit_bytes", "gate_seconds", "log_review_bytes")}
        need(self.resources["gate_seconds"] < self.resources["wall_seconds"]
             and self.resources["owned_rss_bytes"] <= self.resources["job_commit_bytes"],
             "Invalid gate or process budget")
        self.storage_class = resources["storage_class"]
        self.threads = positive_int(resources["threads"])
        need(self.storage_class in {"smoke", "standard", "large"}, "Invalid storage guard class")
        cells = self.nx * self.ny * (self.nbase + self.nnew)
        nodes = (self.nx+1)*(self.ny+1)*(self.nbase+self.nnew+1)
        self.compile_budget = positive_int(resources["offline_build_bytes"])
        need((nodes * 100 + cells * 105) + self.steps * 4000 < self.compile_budget,
             "Configured offline build budget is too small")
        self.mesh = StructuredThermalBlock.from_coordinate_axes(
            np.linspace(float(self.x0), float(self.x0 + self.length), self.nx+1),
            np.linspace(float(self.y0), float(self.y0 + self.width), self.ny+1),
            [float(self.base * i / self.nbase) for i in range(self.nbase+1)] +
            [float(self.base + self.height * i / self.nnew) for i in range(1, self.nnew+1)])
        self.conn = np.asarray(self.mesh.solid_connectivity, dtype=np.int64)
        shape = (self.nbase+self.nnew, self.ny, self.nx)
        self.ids = np.arange(1, cells+1).reshape(shape)
        self.locals = np.asarray(tuple(_FACE_LOCAL_NODES.values()))
        x, y, z = (self.mesh.x_coordinates_m, self.mesh.y_coordinates_m, self.mesh.z_coordinates_m)
        self.volumes = (np.diff(z)[:, None, None]*np.diff(y)[None, :, None]*np.diff(x)[None, None, :]).ravel()
        self.material_commands, _ = generate_mapdl_material_commands(self.card, material_number=1)
        # Frozen generator ends with its own reference/initial temperature. The case governs TUNIF and IC.
        self.material_commands = self.material_commands[:-1]

    def read_source(self, raw):
        need(raw["mapping"] == "topmost_face_average_circular_gaussian" and raw.get("renormalize") is False,
             "This strategy supports topmost circular Gaussian face averages without renormalizing")
        mode = raw["power_mode"]
        power = finite(raw["power_W"])
        if mode == "optical":
            absorption = finite(raw["absorptivity"])
            need(absorption <= 1, "Optical absorptivity must be in [0,1]")
            power *= absorption
        else:
            need(mode == "effective" and "absorptivity" not in raw,
                 "Effective absorbed power must not be multiplied by absorptivity")
        start, stop = exact(raw["on_s"]), exact(raw["off_s"])
        radius, cutoff = float(exact(raw["radius_mm"]) / 1000), finite(raw["cutoff_radius_ratio"])
        need(0 <= start < stop <= self.steps * self.dt and radius > 0 and cutoff > 0
             and isinstance(raw["provenance"], str) and raw["provenance"], "Invalid heat-source definition or provenance")
        return Source(raw["id"], start, stop, exact(raw["offset_x_mm"])/1000,
                      exact(raw["offset_y_mm"])/1000, radius, cutoff, power)

    def as_step(self, time):
        step = exact(time) / self.dt
        need(step.denominator == 1 and 1 <= step <= self.steps, f"Checkpoint is off the time grid: {time}")
        return step.numerator

    def tag(self, step):
        need(type(step) is int and 1 <= step <= self.steps, f"Invalid increment: {step}")
        # 03 is a minimum width. The native ACK writer uses the same ordinal.
        return f"{step:03d}"

    def sample(self, step, phase):
        return (step if phase == "RIGHT" else step - 1) * self.dt

    def columns(self, step):
        if step == 0:
            return 0
        frontier = min(self.speed * self.sample(step, self.birth_phase), self.length)
        index = frontier * self.nx / self.length
        return min(self.nx, math.floor(index + (Fraction(1, 2) if self.birth_rule == "CENTROID" else 0)))

    def active(self, columns):
        live = np.ones_like(self.ids, dtype=bool)
        live[self.nbase:, :, columns:] = False
        return live

    def faces(self, live):
        opposite = ((0, 1), (1, 1), (2, -1), (1, -1), (2, 1), (0, -1))
        exposed = []
        for axis, shift in opposite:
            neighbor = np.roll(live, shift, axis=axis)
            border = [slice(None)] * 3
            border[axis] = 0 if shift == 1 else -1
            neighbor[tuple(border)] = False
            exposed.append(live & ~neighbor)
        cell, side = np.nonzero(np.stack(exposed, axis=-1).reshape((-1, 6)))
        return cell+1, side+1, self.conn[cell[:, None], self.locals[side]]

    def beam_center(self, step, beam):
        t = self.sample(step, self.heat_phase)
        x = self.x0 + min(t, self.print_time) * self.speed + beam.dx
        return x, self.y0 + self.width/2 + beam.dy

    def heating(self, step, columns):
        t = self.sample(step, self.heat_phase)
        xgrid, ygrid = self.mesh.x_coordinates_m, self.mesh.y_coordinates_m
        combined, ledger = {}, []
        for beam in self.sources:
            cx_f, cy_f = self.beam_center(step, beam)
            cx, cy = float(cx_f), float(cy_f)
            enabled = (beam.start < t <= beam.stop if self.heat_phase == "RIGHT"
                       else beam.start <= t < beam.stop)
            power = beam.effective if enabled else 0.
            full = power*aperture(xgrid[0],xgrid[-1],ygrid[0],ygrid[-1],cx,cy,beam.radius,None)
            applied = [0., 0.]
            reach = beam.cutoff*beam.radius
            ix = range(max(0, int(np.searchsorted(xgrid, cx-reach))-1),
                       min(self.nx, int(np.searchsorted(xgrid, cx+reach))))
            iy = range(max(0, int(np.searchsorted(ygrid, cy-reach))-1),
                       min(self.ny, int(np.searchsorted(ygrid, cy+reach))))
            if power:
                for i in ix:
                    top = i < columns
                    iz = len(self.ids)-1 if top else self.nbase-1
                    for j in iy:
                        fraction = aperture(xgrid[i],xgrid[i+1],ygrid[j],ygrid[j+1],cx,cy,beam.radius,beam.cutoff)
                        q = power*fraction
                        if q > 0:
                            area = (xgrid[i+1]-xgrid[i])*(ygrid[j+1]-ygrid[j])
                            elem = int(self.ids[iz,j,i])
                            combined[elem] = combined.get(elem, 0.) + q/area
                            applied[int(top)] += q
            ledger.append({"id": beam.name, "x_m": cx, "y_m": cy, "effective_W": power,
                           "previous_W": applied[0], "deposit_W": applied[1], "applied_W": sum(applied),
                           "spill_W": power-full, "cutoff_W": full-sum(applied)})
        return combined, ledger

    def top_nodes(self, columns):
        live_top = self.conn[self.ids[-1, :, :columns].ravel()-1, 4:]
        return np.unique(live_top)

    def roi_nodes(self, step, columns):
        ids = self.top_nodes(columns)
        x, y = map(float, self.beam_center(step, self.roi_source))
        r2 = np.sum((self.mesh.node_coordinates_m[ids-1,:2]-(x,y))**2,axis=1)
        return [ids[r2 <= radius**2 + 1e-18] for radius in self.roi_radii]

    def preview(self):
        events = sum(self.columns(i) != self.columns(i-1) for i in range(1,self.steps+1))
        need(self.columns(self.steps) == self.nx, "The sampled birth schedule never finishes depositing the track")
        return {"id": self.id, "kind": self.data["case"]["kind"], "strategy": self.strategy,
                "elements": len(self.conn), "nodes": self.mesh.node_count, "initially_active": self.nx*self.ny*self.nbase,
                "steps": self.steps, "dt_exact_s": str(self.dt), "duration_exact_s": str(self.dt*self.steps),
                "dx_exact_mm": str(self.length*1000/self.nx), "birth_events": events,
                "size_mm": [float(v*1000) for v in (self.length,self.width,self.base+self.height)],
                "base_role": self.data["geometry"]["base_role"], "checkpoints": sorted(self.checkpoints),
                "resources": self.resources, "backend": {"name": "ANSYS_BATCH_SMP","threads": self.threads}}

    def solid_commands(self):
        field = build_mapdl_orientation_field([self.axes] * len(self.conn))
        yield from ("/PREP7", "ET,1,278", "KEYOPT,1,3,0", "KEYOPT,1,15,1")
        yield from self.material_commands
        yield from field.commands
        for i, xyz in enumerate(self.mesh.node_coordinates_m, 1):
            yield f"N,{i},"+",".join(map(num,xyz))
        yield from ("TYPE,1", "MAT,1")
        for i, (conn, cs) in enumerate(zip(self.conn, field.coordinate_ids, strict=True), 1):
            yield f"ESYS,{cs}"
            yield f"EN,{i},"+",".join(map(str, conn))
        yield from ("ESYS,0", "CSYS,0", f"ESTIF,{num(self.survival)}", "ALLSEL,ALL")

    def film_commands(self, faces):
        yield from ("ET,2,152","KEYOPT,2,4,1","KEYOPT,2,5,0","KEYOPT,2,8,2","R,2","TYPE,2","MAT,1","REAL,2")
        for i, row in enumerate(faces, len(self.conn)+1):
            yield f"EN,{i},"+",".join(map(str,row))
        yield from ("ESEL,S,TYPE,,2",f"SFE,ALL,1,CONV,0,{num(self.h)}",f"SFE,ALL,1,CONV,2,{num(self.ambient)}","ALLSEL,ALL")

    def setup_commands(self, step, columns, flux, film_name):
        tag = self.tag(step)
        yield from ("FINISH","/CLEAR,NOSTART","/CONFIG,RESUPREC,0",f"/FILNAME,s{tag},1",
                    "/INPUT,model,inp",f"/INPUT,{film_name},inp","FINISH","/SOLU","ANTYPE,TRANS",
                    "TRNOPT,FULL","NROPT,FULL", f"ESEL,S,ELEM,,{int(self.ids[self.nbase,0,0])},{len(self.conn)}","EKILL,ALL")
        if columns:
            for k, row in enumerate(self.ids[self.nbase:].reshape(-1,self.nx)):
                yield f"ESEL,{'S' if k==0 else 'A'},ELEM,,{int(row[0])},{int(row[columns-1])}"
            yield "EALIVE,ALL"
        dt = num(self.dt)
        yield from ("ALLSEL,ALL","TIMINT,ON,THERM","TINTP,,,,1","KBC,1","AUTOTS,OFF","NSUBST,1,1,1",
                    f"DELTIM,{dt},{dt},{dt},OFF",f"/INPUT,tunif{tag},inp","TOFFST,0",
                    "OUTRES,ERASE","OUTRES,NSOL,ALL","EQSLV,SPARSE",f"/INPUT,seed{tag},inp")
        for elem,q in flux.items():
            yield f"SFE,{elem},6,HFLUX,0,{num(q)}"
        yield f"TIME,{dt}"


def gate(tag, phase, max_seconds):
    # Same complete-file handshake as the frozen thermal production deck.
    name = phase.lower()
    return (f"*CFOPEN,{name}{tag},flag","*VWRITE",f"('{phase}_READY_{tag}')","*CFCLOS",
            "BALLOW=0",f"*DO,BWAIT,1,{int(max_seconds*20)}",f"/INQUIRE,BEX,EXIST,g{name}{tag},ok",
            "*IF,BEX,EQ,1,THEN","*EXIT","*ENDIF","/WAIT,0.05","*ENDDO","*IF,BEX,NE,1,THEN",
            "*MSG,FATAL","BATCH_EXTERNAL_GATE_TIMEOUT","*ENDIF",f"/INPUT,g{name}{tag},ok",
            "*IF,BALLOW,NE,1,THEN","*MSG,FATAL","BATCH_EXTERNAL_GATE_REJECTED","*ENDIF")


def vector_file(name, param, count):
    return (f"*CFOPEN,{name},txt",f"*VLEN,{count}",f"*VWRITE,{param}(1)","(E26.17)","*CFCLOS","*VLEN")


def checkpoint_commands(tag):
    return ("FINISH",f"/COPY,s{tag},db,,check{tag},db,,2",
            f"/COPY,s{tag},rth,,check{tag},rth,,2","/POST1")


def decks(case, root, compare=None):
    root = Path(root)
    root.mkdir(exist_ok=False)
    files_size = 0
    def emit(name, commands):
        nonlocal files_size
        out = root / name
        save_lines(out, commands)
        files_size += out.stat().st_size
        need(files_size <= case.compile_budget, "Offline APDL bytes exceeded the case budget")
    emit("model.inp", case.solid_commands())
    n, m = case.mesh.node_count, len(case.conn)
    timeline, master, last_columns = [], [], None
    for step in range(1,case.steps+1):
        tag, columns = case.tag(step), case.columns(step)
        live = case.active(columns)
        if columns != last_columns:
            _, _, film = case.faces(live)
            film_name = f"film{tag}"
            emit(film_name+".inp", case.film_commands(film))
            last_columns = columns
        flux, ledger = case.heating(step,columns)
        setup = tuple(case.setup_commands(step,columns,flux,film_name))
        emit(f"setup{tag}.inp", setup)
        emit(f"pre{tag}.inp", ("ALLSEL,ALL","/NOPR",f"*DIM,LVEC,ARRAY,{m}",f"*DO,II,1,{m}",
                             "*GET,LVEC(II),ELEM,II,ATTR,LIVE","*ENDDO","/GOPR",
                             *vector_file(f"live{tag}","LVEC",m),*gate(tag,"PRE",case.resources["gate_seconds"])))
        emit(f"solve{tag}.inp", ("SOLVE","*GET,CONVOK,ACTIVE,0,SOLU,CNVG","FINISH","SAVE","/POST1","SET,LAST"))
        checkpoint = checkpoint_commands(tag) if step in case.checkpoints or step == 1 else ()
        emit(f"post{tag}.inp", ("ALLSEL,ALL","*IF,CONVOK,NE,1,THEN","*MSG,FATAL","BATCH_NONCONVERGENCE","*ENDIF",
                              f"*DIM,BTEMP,ARRAY,{n}","*VGET,BTEMP(1),NODE,1,TEMP",
                              *vector_file(f"t{tag}","BTEMP",n),*checkpoint,*gate(tag,"POST",case.resources["gate_seconds"])))
        master.extend(f"/INPUT,{phase}{tag},inp" for phase in ("setup","pre","solve","post"))
        row = {"step":step,"tag":tag,"left_s":float((step-1)*case.dt),"right_s":float(step*case.dt),
               "columns":columns,"new_elements":(columns-case.columns(step-1))*case.ny*case.nnew,
               "face_count":len(film),"film":film_name+".inp","loaded_faces":len(flux),
               "checkpoint":step in case.checkpoints,"beams":ledger}
        if compare is not None:
            compare(row, flux, film, (root/"model.inp") if step == 1 else None)
        timeline.append(row)
    emit("run.inp",(*master,"FINISH","*CFOPEN,batch_done,flag","*VWRITE",
                    f"('BATCH_JOB_DONE_{case.steps}')","*CFCLOS"))
    return timeline, files_size
