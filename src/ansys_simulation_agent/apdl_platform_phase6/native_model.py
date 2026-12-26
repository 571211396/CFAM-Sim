"""Compile path increments to the production thermal/reaction conventions."""

from dataclasses import asdict
from fractions import Fraction
import math
from types import SimpleNamespace

import numpy as np

from ansys_simulation_agent.apdl_platform_phase2 import decks
from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_platform_phase3.material import Binding, Card
from ansys_simulation_agent.apdl_platform_phase3.replay import Projection
from ansys_simulation_agent.apdl_platform_phase4 import checkpoint
from ansys_simulation_agent.apdl_platform_phase4.engine import Coupler, Policy, ThermalTrial
from ansys_simulation_agent.apdl_platform_phase4.solids import native_hgen_export
from ansys_simulation_agent.apdl_platform_smp.surface import gate, num, vector_file
from ansys_simulation_agent.orientation import build_mapdl_orientation_field

from .cases import inventory, read_case
from .replay import cured_binding
from .thermal import OfflineHeat


SURVIVAL = 1e-6
LIMITS = {
    "global_active_temperature_abs_K": .010,
    "local_active_temperature_abs_K": .005,
    "global_active_alpha_abs": 1e-4,
    "surface_rate_abs_W": 1e-12,
    "surface_rate_relative": 1e-8,
    "surface_area_relative": 1e-9,
    "cumulative_enthalpy_relative": .03,
    "energy_abs_floor_J": 1e-12,
}
CHECKPOINTS = (1, 2, 3, 4, 23, 59, 91)


class DiscreteHeat(OfflineHeat):
    """Lumped capacities/film, backward Euler and ESTIF-only dead conductivity."""

    def prepare(self, frame, before, seed):
        dt = float(frame.right_s-frame.left_s)
        C = self.lump(frame.active)
        old = self.lump(frame.active & ~frame.born)
        surface, film = np.zeros_like(C), np.zeros_like(C)
        powers = []
        for face in frame.convection_faces:
            nodes = np.asarray(face.node_ids)-1
            power = face.area_m2 * frame.heat.get((face.element_id,face.face_number), 0.)
            powers.append(power)
            surface[nodes] += power/4
            film[nodes] += self.film*face.area_m2/4
        laser = math.fsum(powers)
        require(abs(laser-frame.source_audit["P_FE_applied_total_W"]) <= 1e-12,
                "Surface quadrature disagrees with the projected path loads")
        lhs = np.diag(C+dt*film)
        for nodes, K, live in zip(self.mesh.connectivity, self.ke, frame.active, strict=True):
            lhs[np.ix_(nodes,nodes)] += (dt if live else dt*SURVIVAL)*K
        rhs = C*(seed-self.ambient) + dt*surface
        prior = float(np.dot(old, before-self.ambient))
        birth = float(np.dot(C-old, seed-self.ambient))

        def solve(hgen):
            rates = np.zeros_like(C)
            require(np.isfinite(hgen).all() and (hgen >= 0).all() and not hgen[~frame.active].any(),
                    "Activity and reaction heat do not agree")
            np.add.at(rates, self.mesh.connectivity.ravel(), np.repeat(hgen*self.mesh.volume_m3/8, 8))
            rise = np.linalg.solve(lhs, rhs+dt*rates)
            return ThermalTrial(frame.index, frame.right_s, self.ambient+rise, hgen, self.mesh.volume_m3,
                                laser*dt, birth, dt*float(np.dot(film,rise)),
                                float(np.dot(C,rise))-prior, "INDEPENDENT_NATIVE_DISCRETIZATION")
        return solve


class ProcessModel:
    def __init__(self, config, case, resources, checkpoints):
        self.process, self.settings, self.cards, self.thermal = read_case(config, case)
        self.resources = resources
        self.checkpoints = tuple(checkpoints)
        self.definition = self.process.mesh
        self.steps = len(self.process.intervals)
        self.conn = self.definition.connectivity+1
        self.initial = float(self.settings["ambient_K"])
        self.mesh = SimpleNamespace(node_count=len(self.definition.node_ids))
        require(np.array_equal(np.unique(self.conn), self.definition.node_ids),
                "A native preview requires mesh nodes attached to the defined solid topology")
        self.orientation = build_mapdl_orientation_field(self.definition.axes)
        self.face_material = max(self.cards)+1
        self.physics = DiscreteHeat(self.definition, self.thermal, self.initial, self.settings["film_W_m2K"])

    def tag(self, step):
        return f"{step:03d}"

    def interval(self, step):
        require(1 <= step <= self.steps, "Physical step outside the signed timeline")
        return self.process.intervals[step-1]

    def rows(self):
        release = {m.left_s for m in self.process.motions if m.kind == "release"}
        rows = []
        for frame in self.process.intervals:
            motion = self.process.motions[frame.motion]
            mid = (frame.left_s+frame.right_s)/2
            track = motion.track
            faces = [[f.element_id, f.face_number, list(f.node_ids), f.area_m2] for f in frame.convection_faces]
            rows.append({"step":frame.index, "tag":self.tag(frame.index),
                         "left_s":str(frame.left_s), "right_s":str(frame.right_s),
                         "dt_s":str(frame.right_s-frame.left_s), "source_sample_s":str(mid),
                         "path_start_m":motion.position_at(frame.left_s), "path_end_m":motion.position_at(frame.right_s),
                         "path_mid_m":motion.position_at(mid), "motion":motion.kind, "source_line":motion.source_line,
                         "track":asdict(track) if track else None, "release_at_right":frame.right_s in release,
                         "active":self.definition.element_ids[frame.active].tolist(),
                         "born":self.definition.element_ids[frame.born].tolist(),
                         "exposed":faces, "laser":sorted((e,f,q) for (e,f),q in frame.heat.items()),
                         "laser_energy_J":frame.source_audit["P_FE_applied_total_W"]*float(frame.right_s-frame.left_s),
                         "face_count":len(faces)+len(frame.heat), "checkpoint":frame.index in self.checkpoints})
        return rows

    def inputs(self):
        return {"process":inventory(self.process), "settings":self.settings, "materials":self.cards,
                "clock":self.rows()}

    def coupler(self, pin, *, scheme="explicit"):
        mapping = {}
        for region, cell in zip(self.definition.regions, self.process.cells, strict=True):
            raw = self.cards[cell.track.material]
            value = (cured_binding(raw, cell.existing) if raw.get("reactive", True)
                     else Binding(None, None, "Explicit inert material"))
            require(value.heat is None or value.density_kg_m3 == self.thermal[cell.track.material].density,
                    "Thermal and chemical density disagree on a material region")
            mapping[cell.track.material, str(region)] = value
        card = Card("Phase 6 shared path synthetic process","SYNTHETIC_BENCHMARK","TWO_LAYER_PATH",
                    "SYNTHETIC","Frozen process TOML",pin,mapping)
        return Coupler(Projection(self.definition, "gauss8"), card, Policy(scheme))

    def solid_deck(self):
        yield from ("/PREP7", "/UNITS,SI", "ET,1,278", "KEYOPT,1,3,0",
                    "KEYOPT,1,15,1", f"ESTIF,{num(SURVIVAL)}")
        for mid, card in sorted(self.thermal.items()):
            for label, value in zip(("DENS","C","KXX","KYY","KZZ"),
                                    (card.density,card.heat_capacity,*card.conductivity_W_mK),strict=True):
                yield f"MP,{label},{mid},{num(value)}"
        yield from self.orientation.commands
        for node, xyz in zip(self.definition.node_ids, self.definition.node_xyz_m, strict=True):
            yield f"N,{node},"+",".join(map(num, xyz))
        yield "TYPE,1"
        for element, mat, cs, nodes in zip(self.definition.element_ids, self.definition.material_ids,
                                          self.orientation.coordinate_ids, self.conn, strict=True):
            yield from (f"MAT,{mat}", f"ESYS,{cs}", f"EN,{element},"+",".join(map(str,nodes)))
        yield from ("ESYS,0", "CSYS,0", "ALLSEL,ALL")

    def surfaces(self, frame):
        """Encode separate linear SURF152 overlays for film and mapped laser power."""
        result = []
        eid = len(self.conn)+1
        for typ in (2, 3):
            for face in frame.convection_faces:
                key = face.element_id,face.face_number
                rate = (self.physics.film if typ == 2 else frame.heat.get(key))
                if rate is not None:
                    result.append((eid,typ,face,rate))
                    eid += 1
        return result

    def surface_deck(self, frame):
        yield from ("ET,2,152", "KEYOPT,2,4,1", "KEYOPT,2,5,0", "KEYOPT,2,8,2", "KEYOPT,2,13,1",
                    "ET,3,152", "KEYOPT,3,4,1", "KEYOPT,3,5,0", "KEYOPT,3,8,1",
                    f"MP,DENS,{self.face_material},0", f"MAT,{self.face_material}", "R,2", "REAL,2")
        for eid, typ, face, val in self.surfaces(frame):
            yield f"TYPE,{typ}"
            yield f"EN,{eid},"+",".join(map(str,face.node_ids))
            if typ == 2:
                yield f"SFE,{eid},1,CONV,0,{num(val)}"
                yield f"SFE,{eid},1,CONV,2,{num(self.initial)}"
            else:
                yield f"SFE,{eid},1,HFLUX,0,{num(val)}"
        yield "ALLSEL,ALL"

    def commands(self, step):
        tag = self.tag(step)
        frame = self.interval(step)
        dt = frame.right_s-frame.left_s
        check = step in self.checkpoints
        count, m = self.mesh.node_count, len(self.conn)
        setup = ["FINISH", "/CLEAR,NOSTART", "/CONFIG,RESUPREC,0", f"/FILNAME,s{tag},1",
                 "/INPUT,model,inp", f"/INPUT,film{tag},inp", "FINISH", "/SOLU", "ANTYPE,TRANS",
                 "TRNOPT,FULL","NROPT,FULL", "TIMINT,ON,THERM", "TINTP,,,,1", "KBC,1", "AUTOTS,OFF",
                 "NSUBST,1,1,1", f"DELTIM,{num(dt)},{num(dt)},{num(dt)},OFF", "TOFFST,0",
                 "EQSLV,SPARSE","OUTRES,ERASE","OUTRES,NSOL,ALL","OUTRES,MISC,ALL"]
        setup.extend(f"EKILL,{int(e)}" for e in self.definition.element_ids[~frame.active])
        setup.extend((*seed_gate(tag, self.resources["gate_seconds"]), f"/INPUT,tunif{tag},inp",
                      f"/INPUT,seed{tag},inp", f"TIME,{num(dt)}"))
        pre = ["ALLSEL,ALL", "/NOPR", f"*DIM,LVEC,ARRAY,{m}", f"*DIM,P6MAT,ARRAY,{m}",
               f"*DIM,P6AX,ARRAY,{m}", f"*DO,II,1,{m}", "*GET,LVEC(II),ELEM,II,ATTR,LIVE",
               "*GET,P6MAT(II),ELEM,II,ATTR,MAT", "*GET,P6AX(II),ELEM,II,ATTR,ESYS", "*ENDDO", "/GOPR",
               *vector_file(f"live{tag}","LVEC",m), *vector_file(f"mat{tag}","P6MAT",m),
               *vector_file(f"esys{tag}","P6AX",m), *gate(tag,"PRE",self.resources["gate_seconds"])]
        decks.inject(pre, f"*CFOPEN,pre{tag},flag", *native_hgen_export(tag,self.definition))
        solve = decks.solve_deck(["SOLVE","*GET,CONVOK,ACTIVE,0,SOLU,CNVG","FINISH","SAVE","/POST1","SET,LAST"],
                                dt,True,check)
        face_count = len(self.surfaces(frame))
        post = ["ALLSEL,ALL", "*IF,CONVOK,NE,1,THEN", "*MSG,FATAL", "BATCH_NONCONVERGENCE", "*ENDIF",
                f"*DIM,BTEMP,ARRAY,{count}", "*VGET,BTEMP(1),NODE,1,TEMP",
                *vector_file(f"t{tag}","BTEMP",count), "ESEL,S,TYPE,,2,3",
                "ETABLE,P6HEAT,SMISC,2", "ETABLE,P6AREA,NMISC,1",
                f"*DIM,P6Q,ARRAY,{face_count}", f"*DIM,P6AR,ARRAY,{face_count}", "/NOPR",
                f"*DO,II,1,{face_count}", f"P6E=II+{m}",
                "*GET,P6Q(II),ELEM,P6E,ETAB,P6HEAT", "*GET,P6AR(II),ELEM,P6E,ETAB,P6AREA",
                "*ENDDO", "/GOPR", "ALLSEL,ALL", *vector_file(f"flux{tag}","P6Q",face_count),
                *vector_file(f"area{tag}","P6AR",face_count), *gate(tag,"POST",self.resources["gate_seconds"])]
        return {
            f"film{tag}.inp":list(self.surface_deck(frame)), f"setup{tag}.inp":decks.setup_deck(setup, True),
            f"pre{tag}.inp":decks.pre_deck(pre,tag), f"solve{tag}.inp":solve,
            f"post{tag}.inp":decks.post_deck(post,tag,True,check),
        }

    def contract(self, coupler, process_pin, code):
        body = checkpoint.binding(coupler, thermal_input_sha256=process_pin, dt=Fraction(1), code_files=code)
        del body["clock_dt_s"]
        body["clock_edges_s"] = ["0", *(str(f.right_s) for f in self.process.intervals)]
        return body


def seed_gate(tag, seconds):
    marker = f"gseed{tag}"
    return ("P6READY=0", f"*DO,P6WAIT,1,{int(seconds*20)}", f"/INQUIRE,P6FOUND,EXIST,{marker},ok",
            "*IF,P6FOUND,EQ,1,THEN", "*EXIT", "*ENDIF", "/WAIT,0.05", "*ENDDO",
            "*IF,P6FOUND,NE,1,THEN", "*MSG,FATAL", "BATCH_EXTERNAL_GATE_TIMEOUT", "*ENDIF",
            f"/INPUT,{marker},ok", "*IF,P6READY,NE,1,THEN", "*MSG,FATAL",
            "BATCH_EXTERNAL_GATE_REJECTED", "*ENDIF")


def physics_reference(case, coupler, contract):
    """Independent solve for every planned step, used only as scientific comparison."""
    model = case.definition
    state = coupler.initial(np.full(len(model.node_ids),case.initial), checkpoint.identity(contract))
    native_fields, chemistry, heat, sources = [], [], [], []
    for frame in case.process.intervals:
        seed = case.physics.seed(state.temperature_K, state.active, frame)
        prepared = coupler.prepare(state, frame.right_s, seed, frame.active)
        solve = case.physics.prepare(frame, state.temperature_K, seed)
        accepted = coupler.advance(prepared, lambda _step, q, _trial: solve(q))
        state = accepted.state
        native_fields.append(state.temperature_K)
        chemistry.append(state.alpha)
        heat.append(accepted.mapped_hgen_W_m3)
        sources.append(accepted.energy_increment.laser_J)
    return {"temperature_K":np.stack(native_fields), "alpha":np.stack(chemistry), "hgen_W_m3":np.stack(heat),
            "laser_energy_J":np.asarray(sources), "ledger":asdict(state.ledger)}
