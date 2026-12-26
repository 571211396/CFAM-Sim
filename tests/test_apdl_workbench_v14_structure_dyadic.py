import ast
import operator
from io import StringIO
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ansys_simulation_agent.apdl_workbench_v14 import (
    registry, structure, structure_dyadic, structure_live, structure_production, structure_publication,
    thermal_convergence, thermal_dyadic, thermal_interruption, thermal_residual_study,
)


def binary64_expression(node):
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -binary64_expression(node.operand)
    operations = {ast.Add: operator.add, ast.Mult: operator.mul, ast.Pow: operator.pow}
    return operations[type(node.op)](binary64_expression(node.left), binary64_expression(node.right))


class StructuralCoordinates(unittest.TestCase):
    def test_public_production_engine_uses_isolated_sampler_and_bulk_dpf(self):
        template = structure.previous.TEMPLATE
        engine = ast.parse(structure_production.engine_bytes(template))
        calls = {n.func.id for n in ast.walk(engine) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        self.assertIn("StructureResourceMonitor", calls)
        self.assertNotIn("TimedMonitor", calls)
        self.assertEqual(structure_production.MONITOR["resource_freshness_s"], 8)
        worker = ast.parse(structure_production.worker_bytes(template))
        self.assertTrue(any(isinstance(n, ast.ImportFrom) and n.module.endswith(".structure_bulk_reader")
                            and [name.name for name in n.names] == ["check_checkpoint"] for n in ast.walk(worker)))
        self.assertIs(registry.channel(structure_production.PREFIX + "fixture"), structure_production)
        self.assertIn(structure_production, registry.STRUCTURAL_CHANNELS)

    def test_stage_receipt_does_not_shadow_the_live_input_audit(self):
        template = (structure.previous.TEMPLATE / structure_live.ENGINE).read_text("utf-8")
        engine = ast.parse(structure_live.bind_engine(structure_publication.prepare_engine(template)))
        run = next(node for node in engine.body if isinstance(node, ast.FunctionDef) and node.name == "run")
        self.assertFalse(any(isinstance(node, ast.Name) and node.id == "audit" and isinstance(node.ctx, ast.Store)
                             for node in ast.walk(run)))
        calls = [node for node in ast.walk(run) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                 and node.func.id == "audit"]
        self.assertEqual({call.args[3].value for call in calls},
                         {"JOINT_PRELAUNCH_INTEGRITY.json", "JOINT_POSTRUN_INTEGRITY.json"})

    def test_dyadic_expressions_preserve_binary64(self):
        for x in (0.0, 0.000575, -0.0036250000000000002, 0.0011875000000000002,
                  np.nextafter(0.0, 1.0), np.finfo(float).max):
            with self.subTest(x=x):
                encoded = structure_dyadic.dyadic_expression(x)
                tree = ast.parse(encoded, mode="eval")
                self.assertEqual(binary64_expression(tree.body).hex(), float(x).hex())

    def test_presolve_gate_keeps_one_neighbour_limit_and_node_identity(self):
        x = 0.000575
        mesh = SimpleNamespace(connectivity=np.array([[0]]), node_ids=np.array([1]),
                               node_xyz_m=np.array([[0.0, 0.0, x]]))
        row = {"active": [True], "physical_step": 12, "native_stage": 1}
        just_inside = np.nextafter(x, -np.inf)
        too_far = np.nextafter(just_inside, -np.inf)
        publications = []
        monitor = SimpleNamespace(work=Path("work"),
            publish=lambda *args: publications.append(args) or {"sha256": "A" * 64},
            lifecycle_event=lambda *args, **kwargs: None)
        path = monitor.work / "coords001.txt"
        for node, z, accepts in ((1, just_inside, True), (1, too_far, False), (2, x, False)):
            with self.subTest(node=node, z=z):
                stream = StringIO()
                np.savetxt(stream, [[node, 0, 0, z]], fmt="%.17E")
                raw = stream.getvalue().encode("ascii")
                with patch.object(structure_dyadic, "read_closed", return_value=(raw, {"sha256": "A" * 64, "identity": []})):
                    if accepts:
                        proof = structure_dyadic.verify_pre_coordinates(monitor, mesh, row, path)
                        self.assertEqual(proof["adjacent_binary64_components"], 1)
                    else:
                        with self.assertRaises(ValueError):
                            structure_dyadic.verify_pre_coordinates(monitor, mesh, row, path)
        self.assertEqual(len(publications), 1)


class ThermalCoordinates(unittest.TestCase):
    def test_shared_node_deck_preserves_coordinates_and_other_commands(self):
        x = float.fromhex("0x1.cac083126e978p-10")
        mesh = SimpleNamespace(connectivity=np.array([[0, 1]]), node_ids=np.array([1, 2]),
                               node_xyz_m=np.array([[0., 0., x], [0., -x, x]]))
        model = ["CSYS,0", f"N,1,0,0,{x:.17g}", f"N,2,0,{-x:.17g},{x:.17g}", "EN,1,1,2"]
        pre = ["ALLSEL,ALL", "*CFOPEN,pre001,flag", "BALLOW=0"]
        mock = SimpleNamespace(definition=mesh, checkpoints=(1,3), tag=lambda step: f"{step:03}",
            solid_deck=lambda: model, commands=lambda step: {
                f"pre{step:03}.inp": [line.replace("001", f"{step:03}") for line in pre]})
        before, after = thermal_dyadic.changed_inputs(mock,b"class ProcessWindow(BprSupervisor):\n"
            b"    def accept_pre(self, monitor, path, data, pin):\n        super().accept_pre(monitor,path,data,pin)\n")
        self.assertEqual(set(before),set(after))
        self.assertNotIn("thermal/pre002.inp",after)
        lines = after["thermal/model.inp"].decode("ascii").splitlines()
        values = {}
        found = []
        for line in lines:
            if line.startswith("WBNC"):
                symbol, expression = line.split("=")
                values[symbol] = binary64_expression(ast.parse(expression,mode="eval").body)
            elif line.startswith("N,"):
                _, node, *args = line.split(",")
                self.assertEqual(int(node),len(found)+1)
                found.append([values[arg] if arg != "0" else 0. for arg in args])
        np.testing.assert_array_equal(np.asarray(found).view("<u8"),mesh.node_xyz_m.view("<u8"))
        self.assertEqual([line for line in lines if not line.startswith(("WBNC","N,"))],[model[0],model[-1]])
        for tag in ("001","003"):
            pre = after[f"thermal/pre{tag}.inp"].decode("ascii").splitlines()
            self.assertLess(pre.index(f"*CFOPEN,coords{tag},txt"),pre.index(f"*CFOPEN,pre{tag},flag"))
            self.assertEqual([line for line in pre if line.startswith("*CFOPEN")],
                             [f"*CFOPEN,coords{tag},txt",f"*CFOPEN,pre{tag},flag"])

    def test_thermal_presolve_reads_all_nodes_and_rejects_two_ulp_before_publication(self):
        z = float.fromhex("0x1.cac083126e978p-10")
        mesh = SimpleNamespace(node_ids=np.array([1,2]),node_xyz_m=np.array([[0.,0.,z],[0.,0.,0.]]))
        publications = []
        monitor = SimpleNamespace(work=Path("work"), lifecycle_event=lambda *args,**kwargs: None,
                                  publish=lambda *a: publications.append(a) or {"sha256":"A"*64})
        near = np.nextafter(z,np.inf)
        for node, value, accepts in ((1,near,True),(1,np.nextafter(near,np.inf),False),(2,z,False)):
            with self.subTest(node=node,value=value):
                fields = f"{node} 0 0 {value:.17E}\n2 0 0 0\n".encode("ascii")
                proof = {"sha256":"A"*64,"identity":[1,2]}
                with patch.object(thermal_dyadic,"read_closed",return_value=(fields,proof)):
                    if accepts:
                        result = thermal_dyadic.verify_pre_coordinates(monitor,mesh,1,"001")
                        self.assertEqual(result["adjacent_binary64_components"],1)
                    else:
                        with self.assertRaises(ValueError):
                            thermal_dyadic.verify_pre_coordinates(monitor,mesh,1,"001")
        self.assertEqual(len(publications),1)

    def test_heat_convergence_command_is_the_only_setup_change(self):
        deck = ["NROPT,FULL","TIMINT,ON,THERM","NSUBST,1,1,1","TIME,0.025"]
        revised = thermal_convergence.insert_tolerance(deck)
        self.assertEqual(revised, [deck[0],"CNVTOL,HEAT,1,1E-08,2",*deck[1:]])
        with self.assertRaises(ValueError):
            thermal_convergence.insert_tolerance(revised)
        with self.assertRaises(ValueError):
            thermal_convergence.insert_tolerance(deck[1:])

    def test_thermal_residual_check_handles_cooling_without_a_laser_load(self):
        heat = SimpleNamespace(_update=lambda frame:None,n=1,ambient=298.15,
            radiation=SimpleNamespace(environment_K=298.15,interpolate=lambda temp:temp*0.),
            film_load=np.array([2.]),bath_load=np.array([0.]),
            diagonal=np.array([0]),columns=np.array([0]),indptr=np.array([0,1]),
            _matrix_terms=lambda frame,temp:(np.array([4.]),np.array([0.])),
            face_book=SimpleNamespace(index={},areas=np.empty(0),nodes=np.empty((0,4),dtype=int)),
            radiation_faces_for=lambda frame:np.empty(0,dtype=int),
            mesh=SimpleNamespace(connectivity=np.zeros((1,8),dtype=int),volume_m3=np.array([1.])))
        frame = SimpleNamespace(heat={},left_s=0,right_s=2,index=1)
        pre = 298.15+12.
        result,residual,iterations,_ = thermal_residual_study.Increment(
            heat,frame,np.array([pre]),np.array([0.])).converge()
        self.assertAlmostEqual(float(result[0]),298.15+6.)
        self.assertEqual(iterations,1)
        self.assertLessEqual(residual,thermal_residual_study.HEAT_NORM_W)

    def test_interruption_cannot_extend_post_with_trailing_pre_or_an_ack_gap(self):
        ack = {(1,"PRE"):{},(1,"POST"):{},(2,"PRE"):{},(2,"POST"):{},(3,"PRE"):{}}
        self.assertEqual(thermal_interruption.committed_extent(ack),(2,3))
        ack.pop((1,"POST"))
        with self.assertRaises(ValueError):
            thermal_interruption.committed_extent(ack)
