"""Offline tests for changed material, boundary, recovery and structural interfaces."""

from dataclasses import asdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))

from ansys_simulation_agent.apdl_platform_phase3.history import sha_file
from ansys_simulation_agent.apdl_platform_phase4 import checkpoint
from ansys_simulation_agent.apdl_platform_phase5.history import Increment
from ansys_simulation_agent.apdl_platform_phase6.replay import gauges
from ansys_simulation_agent.apdl_platform_phase6.solid_reference import Hex8Reference
from ansys_simulation_agent.apdl_platform_phase6.subcells import split_hex8
from ansys_simulation_agent.apdl_workbench import native,project
from ansys_simulation_agent.apdl_workbench_v11 import recovery
from ansys_simulation_agent.apdl_workbench_v13 import production_model, thermal_tracks
from ansys_simulation_agent.apdl_workbench_v14 import (
    analysis, continuation, joint_store, material_tables, model, native_data, reference, registry,
    release, spreadsheets, structure, structure_mesh, thermal_publication,
)


EXAMPLE = ROOT/"workbench/v14/validation/v14_substrate_coupling_check.apdl.json"
PIN = "1"*64
from ansys_simulation_agent.portable import WORK as WORKSPACE
TEST_DATA=WORKSPACE/"workbench"
TEST_DATA.mkdir(parents=True,exist_ok=True)
CODE = {"independent_offline_test.py":"2"*64}


def example():
    source = model.compile_document(project.read_project(EXAMPLE),EXAMPLE.parent)
    return model.compile_document(model.thermal_stage(source,EXAMPLE),EXAMPLE.parent).model


def initial(thermal,coupler):
    contract = thermal.contract(coupler,PIN,CODE)
    state = coupler.initial(np.full(thermal.mesh.node_count,thermal.start_temperature),checkpoint.identity(contract))
    return state,contract


def step(thermal,coupler,state,n):
    frame = thermal.interval(n)
    seed = thermal.physics.seed(state.temperature_K,state.active,frame)
    prepared = coupler.prepare(state,frame.right_s,seed,frame.active)
    solve = thermal.physics.prepare(frame,state.temperature_K,seed)
    return seed,coupler.advance(prepared,lambda _step,hgen,_trial:solve(hgen))


class WorkbenchV14Test(unittest.TestCase):
    def test_rectangular_subcell_reference_and_gauss_ownership(self):
        case = example()
        mapping = split_hex8(case.definition, (2, 2, 4))
        inherited = np.bincount(8*mapping.parent_index+mapping.parent_gauss_index)
        np.testing.assert_array_equal(inherited, np.full(8*len(case.conn), 2))
        a = Hex8Reference(mapping.mesh)
        b = structure_mesh.RectangularReference(mapping.mesh)
        np.testing.assert_allclose(a.gradient, b.gradient, atol=1e-10, rtol=3e-14)
        np.testing.assert_allclose(a.bbar, b.bbar, atol=1e-10, rtol=3e-14)
        mesh = mapping.mesh
        live = np.ones(len(mesh.element_ids), dtype=bool)
        compliance = np.broadcast_to(np.diag([3,4,5,8,9,10])*1e-10, (len(live),8,6,6))
        eigenstrain = np.zeros((len(live),8,6))
        eigenstrain[:,:,0] = (3e-4+2e-5*mapping.parent_gauss_index)[:,None]
        eigenstrain[:,:,2] = 2e-4
        from ansys_simulation_agent.apdl_platform_phase5.mechanics import legacy_mechanics

        fixture = legacy_mechanics().prescribed(SimpleNamespace(coordinates_m=mesh.node_xyz_m,connectivity=mesh.connectivity),
                                               np.ones(len(mesh.node_ids),dtype=bool),gauges(mesh))
        for constraints in (fixture, dict.fromkeys(range(mesh.node_xyz_m.size),0.)):
            previous = a.solve(live,constraints,compliance,eigenstrain,formulation="BBAR")
            current = b.solve(live,constraints,compliance,eigenstrain,formulation="BBAR")
            np.testing.assert_allclose(previous.displacement_m,current.displacement_m,rtol=0,atol=5e-12)
            np.testing.assert_allclose(previous.stress_Pa,current.stress_Pa,rtol=0,atol=5e-3)
            np.testing.assert_allclose(previous.reaction_N,current.reaction_N,rtol=0,atol=1e-8)
        varying = compliance.copy()
        varying[0,1,0,0] *= 1.2
        with self.assertRaisesRegex(ValueError,"材料柔度"):
            b.solve(live,fixture,varying,eigenstrain,formulation="BBAR")
        base = case.definition
        z = base.node_xyz_m[base.connectivity,2]
        lower, upper = z.min(axis=1), z.max(axis=1)
        plane = float(np.unique(upper)[0])
        graded = structure_mesh.split_thickness_slabs(base, [(float(lower[0]),plane)], 4)
        below = {tuple(sorted(base.connectivity[i,4:])): i for i in np.flatnonzero(upper == plane)}
        above = {tuple(sorted(base.connectivity[i,:4])): i for i in np.flatnonzero(lower == plane)}
        shared = below.keys() & above.keys()
        self.assertTrue(shared)
        sub = graded.mesh
        sub_z = sub.node_xyz_m[sub.connectivity,2]
        for key in shared:
            a = (graded.parent_index == below[key]) & (sub_z.max(axis=1) == plane)
            b = (graded.parent_index == above[key]) & (sub_z.min(axis=1) == plane)
            self.assertEqual({tuple(sorted(f)) for f in sub.connectivity[a,4:]},
                             {tuple(sorted(f)) for f in sub.connectivity[b,:4]})
        dims = np.ptp(case.definition.node_xyz_m[case.definition.connectivity], axis=1)
        self.assertEqual(structure_mesh.geometry(dims, (2,2,2))["elements"], 8*len(case.conn))
        self.assertGreater(structure_mesh.geometry(dims, (2,2,32))["parents_at_or_above_warning_limit"], 0)

    def test_normal_radiative_publication_binds_nodal_runtime(self):
        root, kernel = native.kernel()
        published = thermal_publication.scripts(root, kernel, PIN)
        from ansys_simulation_agent.apdl_platform_phase6.native_release import ENGINE

        run = published[ENGINE]
        self.assertIn("thermal_publication import load_model, WORKER", run)
        self.assertIn("surf152_reference import window as ProcessWindow", run)
        self.assertIn("thermal_publication import entry", published["batch_entry.py"])
        self.assertIs(registry.channel(thermal_publication.PREFIX+"test"), thermal_publication)
        for name, text in published.items():
            compile(text, name, "exec")

    def test_sensible_enthalpy_integration_and_density_guard(self):
        card = {"density_kg_m3":1000.,"heat_capacity_J_kgK":1000.,"conductivity_W_mK":1.,
                "birth_K":300.,"valid_T_K":[290.,310.],"density_basis":material_tables.FIXED_VOLUME,
                "temperature_table":{"temperature_K":[290.,310.],"density_kg_m3":[1000.,1040.],
                    "heat_capacity_J_kgK":[1000.,1200.],"conductivity_W_mK":[1.,[1.5,2.,2.5]]}}
        law = material_tables.ThermalLaw(card,mode="DEPOSITION_THERMAL",ambient=290.)
        self.assertAlmostEqual(law.enthalpy(300.),10*1e6 + 6000*100 + 20*1000/3,places=7)
        self.assertTrue(np.array_equal(law.conductivities(300.),[1.25,1.5,1.75]))
        self.assertIn("MPDATA,DENS,2,1,1000,1040",list(law.commands(2)))
        with self.assertRaisesRegex(ValueError,"固定体积"):
            material_tables.ThermalLaw(card,mode="COUPLED",ambient=290.)

    def test_disabled_radiation_and_constant_properties_retain_v13_solution(self):
        doc = model.new_project("v14_legacy_overlap")
        doc["boundaries"]["radiation"] = {"enabled":False}
        latest = model.compile_document(doc,EXAMPLE.parent).model
        older = thermal_tracks.compile_document(model.without_radiation(doc),EXAMPLE.parent).model
        self.assertEqual(older.definition.fingerprint(),latest.definition.fingerprint())
        left,right = older.coupler(PIN),latest.coupler(PIN)
        a,_ = initial(older,left)
        b,_ = initial(latest,right)
        for n in sorted({1,2,3,*range(4,12)}):
            _,last_a = step(older,left,a,n)
            _,last_b = step(latest,right,b,n)
            a,b = last_a.state,last_b.state
            np.testing.assert_array_equal(a.temperature_K,b.temperature_K)
            self.assertAlmostEqual(a.ledger.residual_J,b.ledger.residual_J,places=13)

    def test_native_commands_and_piecewise_production_restart(self):
        thermal = example()
        coupled = thermal.coupler(PIN)
        state,contract = initial(thermal,coupled)
        decks = production_model.compiled_decks(thermal)
        proof = release.audit(thermal,decks)
        self.assertEqual(proof["verified_steps"],43)
        self.assertTrue(any(s.startswith("MPDATA,KXX,2") for s in decks["model.inp"]))
        self.assertIn("KEYOPT,4,8,3",decks["film001.inp"])
        self.assertIn("ESEL,S,TYPE,,2,4",decks["post001.inp"])
        self.assertIn(43,thermal.checkpoints)
        self.assertLess(thermal.radiation.max_relative_interpolation_bound(),1e-3)
        b,k = native.kernel()
        signed = release.scripts(b,k,"0"*64)
        compile(signed[native.WINDOW],native.WINDOW,"exec")
        compile(continuation.engine(signed[release.native_release.ENGINE]),"continuation_engine","exec")
        subset,rows,marks = continuation.decks_and_rows(thermal,4,10)
        self.assertEqual(marks,(4,10))
        self.assertEqual(sum(commands.count("SOLVE") for commands in subset.values()),7)
        self.assertTrue(rows[3]["checkpoint"])
        for i in range(1,4):
            _,accepted = step(thermal,coupled,state,i)
            state = accepted.state
        with TemporaryDirectory(dir=TEST_DATA) as location:
            cp = Path(location)/checkpoint.name(state)
            pin = checkpoint.save(cp,state=state,contract=contract,accepted=accepted)
            restored = recovery.decode(cp.read_bytes(),pin,contract,coupled,3)
            with self.assertRaises(ValueError):
                recovery.decode(cp.read_bytes()+b"bad",pin,contract,coupled,3)
            a,b = state,restored
            for i in range(4,11):
                _,first = step(thermal,coupled,a,i)
                _,second = step(thermal,coupled,b,i)
                a,b = first.state,second.state
                for name in checkpoint.ARRAYS:
                    np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                self.assertEqual(a.ledger,b.ledger)
            self.assertGreater(b.ledger.reaction_J,0)
            self.assertLess(abs(b.ledger.residual_J),1e-5)

    def test_oneway_thermoplastics_have_no_cure_and_hot_base_is_excluded(self):
        doc = model.new_project("v14_inert_qc")
        doc["mode"] = "THERMAL_CURE"
        doc["materials"][1].update(polymer_family="THERMOPLASTIC",cure=None)
        thermal = model.compile_document(doc,EXAMPLE.parent).model
        controller = thermal.coupler(PIN)
        self.assertFalse(controller.reactive.any())
        doc["substrate_print"]["substrate"]["bottom"] = {"type":"CONVECTION","ambient_K":330.,"film_W_m2K":100.}
        with self.assertRaisesRegex(ValueError,"基板加热"):
            model.compile_document(doc,EXAMPLE.parent)

    def test_lossless_reactive_storage_and_reference_keep_chemical_identity(self):
        thermal = example()
        controller = thermal.coupler(PIN)
        state,contract = initial(thermal,controller)
        with TemporaryDirectory(dir=TEST_DATA) as location:
            path = Path(location)/"joint010.npz"
            for index in range(1,11):
                _,result = step(thermal,controller,state,index)
                state = result.state
            # Keep the scientific result from the independent method and give
            # the serialization fixture the native format's required source.
            from dataclasses import replace
            result = replace(result,source="MAPDL_TEMP_PRE_HGEN_VOLU_AND_NATIVE_SURFACE_POWER")
            joint_store.save(path,state=state,accepted=result,contract=contract,coupler=controller,reversible=False)
            packet = joint_store.load(path.read_bytes(),field={"active":state.active},clock=thermal.interval(10),
                born_step=state.born_step,reactive=thermal.reactive_cells,
                commit={"contract_sha256":state.parent_identity,"native_checkpoint":{}},
                packet={"cumulative":asdict(state.ledger)})
            for key in ("alpha","alpha_rate_s_inv","alpha_at_birth","born_step"):
                np.testing.assert_array_equal(packet[key],getattr(state,key))
            np.testing.assert_array_equal(packet["alpha_left"],result.alpha_left)
            np.testing.assert_array_equal(packet["reaction_energy_J_by_point"],result.reaction_energy_J_by_point)
            indices = np.flatnonzero(thermal.reactive_cells)
            view = reference.AlphaReference(state.alpha[indices][None,:,:],indices,len(state.active))
            live = thermal.reactive_cells & state.active
            np.testing.assert_array_equal(view[0,live],state.alpha[live])

    def test_probe_geometry_and_linear_threshold_duration(self):
        thermal = example()
        xyz = thermal.definition.node_xyz_m
        ramp = 299 + 4000*xyz[:,2]
        active = thermal.interval(thermal.steps).active
        gradient = native_data.spatial_gradient(ramp,xyz,thermal.definition.connectivity,active)
        np.testing.assert_allclose(gradient[active,:,2],4000,atol=1e-7)
        stats = analysis.thermal_surfaces(thermal,thermal.steps,ramp,np.array([.002,.0015,.0012]),0.002,None)
        self.assertGreater(stats["surface_ROI_max_K"],stats["joined_interface_ROI_mean_K"])
        pts = [{"time_exact_s":t,"T":v} for t,v in (("0",300.),("1",320.),("3",300.),("4",None))]
        self.assertEqual(analysis.point_duration(pts,"T",310.)["duration_at_or_above_s"],1.5)

    def test_excel_and_csv_pointed_material_tables(self):
        rows = [["temperature_C","heat_capacity_J_kgK","kx_W_mK","ky_W_mK","kz_W_mK"],
                [20,1000,1,2,3],[100,1100,2,3,4]]
        with TemporaryDirectory(dir=TEST_DATA) as location:
            p = Path(location)
            sheet = spreadsheets.write(p/"material.xlsx",{"table":rows})
            text = p/"material.csv"
            text.write_text("\n".join(",".join(map(str,r)) for r in rows),encoding="utf-8")
            a,meta = material_tables.import_table(sheet)
            b,_ = material_tables.import_table(text)
            self.assertEqual(a,b)
            self.assertAlmostEqual(a["temperature_K"][0],293.15)
            self.assertEqual(meta["sha256"],sha_file(sheet))

    def test_release_spatial_gate_rejects_unresolved_local_extrema(self):
        thermal = example()
        controller = thermal.coupler(PIN)
        state,_ = initial(thermal,controller)
        increments = []
        for frame in thermal.process.intervals:
            seed,result = step(thermal,controller,state,frame.index)
            state = result.state
            increments.append(Increment(frame.index,frame.left_s,frame.right_s,seed,state.temperature_K,state.active,
                state.born_step,result.alpha_left,state.alpha,state.alpha_at_birth,state.alpha_rate_s_inv,
                "OFFLINE_TEST_REFERENCE",str(frame.index),asdict(state.ledger)))
        nodes = np.unique(thermal.definition.connectivity[state.active])
        last_change = float(np.nanmax(state.alpha-result.alpha_left))
        maximum = float(state.temperature_K[nodes].max())
        self.assertLessEqual(maximum,thermal.settings["release_max_K"])
        self.assertLessEqual(last_change,thermal.settings["release_max_delta_alpha"])
        dataset = SimpleNamespace(model=thermal,count=thermal.steps,identity="OFFLINE_TEST_REFERENCE",
                series=[{"physical_time_s":"2","release_eligibility":{"eligible":True}}],
                increments=lambda:iter(increments),release_sha="OFFLINE_TEST_REFERENCE",
                candidate="OFFLINE_TEST_ONLY",evidence="OFFLINE_TEST_ONLY")
        with TemporaryDirectory(dir=TEST_DATA) as location:
            with self.assertRaisesRegex(ValueError,"AFTER_RELEASE.*peak_Sxx"):
                structure.compile_events(dataset,Path(location)/"spatial_gate",[1,thermal.steps],z_children=4)

    def test_selected_analytic_release_events_keep_equal_time_identity(self):
        doc = project.read_project(EXAMPLE)
        doc["mode"] = "THERMAL_STRESS"
        for card in doc["materials"]:
            card["mechanical"] = {"symmetry":"isotropic","E_Pa":3.1e9,"nu":.28,"cte_per_K":[2.6e-5]*3}
        compiled = model.compile_document(doc,EXAMPLE.parent)
        thermal = model.compile_document(model.thermal_stage(compiled,EXAMPLE),EXAMPLE.parent).model
        order = []
        left = np.full(thermal.mesh.node_count,298.5)
        alpha = np.full((len(thermal.conn),8),np.nan)
        for f in thermal.process.intervals:
            after = np.full_like(left,302. if f.index==thermal.steps else 298.5)
            order.append(Increment(f.index,f.left_s,f.right_s,left,after,f.active,
                np.where(f.active,thermal.definition.first_active_step,-1),alpha,alpha,alpha,alpha,
                "OFFLINE_ANALYTIC_TEST",str(f.index),{}))
            left = after
        dataset = SimpleNamespace(model=thermal,count=thermal.steps,identity="OFFLINE_ANALYTIC_TEST",
                series=[{"physical_time_s":"2","release_eligibility":{"eligible":True}}],
                increments=lambda:iter(order),release_sha="OFFLINE_ANALYTIC_TEST",
                candidate="OFFLINE_TEST_ONLY",evidence="OFFLINE_TEST_ONLY")
        with TemporaryDirectory(dir=TEST_DATA) as location:
            target = Path(location)/"events"
            graph = structure.compile_events(dataset,target,[1,thermal.steps],z_children=2)
            decisions = [row for row in graph["events"] if row.get("native_stage")]
            self.assertEqual([e["role"] for e in decisions[-2:]],["BEFORE_RELEASE","AFTER_RELEASE"])
            self.assertEqual({e["physical_time_s"] for e in decisions[-2:]},{"2"})
            self.assertNotEqual(decisions[-2]["event_id"],decisions[-1]["event_id"])
            held,free = [e["same_mesh_BBAR_measures"] for e in decisions[-2:]]
            expected = 3.1e9*2.6e-5*(302.-298.5)/(1-2*.28)
            self.assertAlmostEqual(held["peak_Sxx_Pa"],expected,places=5)
            self.assertLess(free["peak_Sxx_Pa"],1e-5)
            self.assertEqual((target/structure.MASTER).read_text("ascii").splitlines()[-1],"/EXIT,NOSAVE")


if __name__=="__main__":
    unittest.main()
