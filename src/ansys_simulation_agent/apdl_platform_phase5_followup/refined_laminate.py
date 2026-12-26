"""Four-through-thickness laminate with the frozen 149-frame material history."""

import argparse
import importlib.util
from fractions import Fraction
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np

from ansys_simulation_agent.apdl_platform.paths import PROJECT, project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase3.replay import Projection, atomic_npz
from ansys_simulation_agent.apdl_platform_phase5.mechanics import legacy_mechanics
from ansys_simulation_agent.apdl_platform_phase5.native import (
    TOLERANCE, decode_inputs, driver, mesh_for_apdl, render_model,
)
from ansys_simulation_agent.apdl_platform_phase6.solid_reference import Hex8Reference, check_gauss_recovery
from ansys_simulation_agent.apdl_platform_phase6.subcells import split_hex8
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.evidence import read_json, write_json

from . import coordinate_release as coordinate, native_checks, native_suite, structural_dpf
from .fixtures import axial_card, axial_gauge


BASE = "apdl_phase5_structure_laminate_20261202_coord_r2"
BASE_SHA = "RETIRED_NOT_A_PUBLIC_INPUT"
NAME = "apdl_phase5_laminate_z4_20261203_r3"
ENGINE = "signed_refined_laminate_engine.py"
REFERENCE = "SOLID185_BBAR_FOUR_Z_CELLS_PER_MATERIAL_LAYER_V1"
SOURCE = PROJECT/"results/apdl_platform_phase5/20261202/closeout_development/verification/process"
ENTRY = """from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT.parents[2] / "src"))
from ansys_simulation_agent.apdl_platform_phase5_followup.refined_laminate import entry
if __name__ == "__main__":
    raise SystemExit(entry(ROOT))
"""


def frozen_deck_state(path, mesh):
    """Read exactly the per-parent law and eigenstrain previously written to MAPDL."""
    lines = path.read_text("ascii").splitlines()
    require(lines.count("KEYOPT,1,2,0") == 1 and np.array_equal(mesh.axes, np.broadcast_to(np.eye(3), mesh.axes.shape)),
            "The frozen laminate requires its original B-bar and aligned material frame")
    cards = {}
    element_material = np.zeros(len(mesh.element_ids), dtype=int)
    eigen = np.full((len(mesh.element_ids), 8, 6), np.nan)
    current = None
    for line in lines:
        p = line.split(",")
        if p[0] == "MP":
            cards.setdefault(int(p[2]), {})[p[1]] = float(p[3])
        elif p[0] == "MAT":
            current = int(p[1])
        elif p[0] == "EN":
            i = int(p[1])-1
            require(np.array_equal(np.asarray(p[2:], dtype=int), mesh.connectivity[i]+1),
                    "Frozen deck connectivity changed")
            element_material[i] = current
        elif p[:2] == ["INISTATE", "DEFINE"]:
            i = int(p[3])-1
            j = np.flatnonzero(mesh.connectivity[i]+1 == int(p[2]))
            require(len(j) == 1, "Frozen initial strain is not on the expected parent node")
            eigen[i, j[0]] = -np.array(p[6:], dtype=float)
    require(np.isfinite(eigen).all() and np.array_equal(eigen, np.repeat(eigen[:, :1], 8, axis=1)),
            "Uniform frozen INISTATE lineage is required for exact thickness replication")
    names = ("EX", "EY", "EZ", "GXY", "GYZ", "GXZ")
    require(all(c["PRXY"] == c["PRYZ"] == c["PRXZ"] == 0 for c in cards.values()),
            "The frozen laminate analytical reference expects zero Poisson coupling")
    compliance = np.stack([np.diag(1/np.array([cards[mat][key] for key in names]))
                           for mat in element_material])
    return compliance, eigen


def beam_reference(mesh, constitutive, eigen, points):
    _, y, z = mesh.node_xyz_m.T
    thickness = float(np.ptp(z))
    width = float(np.ptp(y))
    modulus, strain = [], []
    for mid in (1, 2):
        same = mesh.material_ids == mid
        sx = constitutive[same, 0, 0]
        q = eigen[same, :, 0]
        require(np.ptp(sx) == 0. and np.ptp(q) < 1e-10, "Each analytical layer must be uniform")
        modulus.append(1/sx[0])
        strain.append(float(q.mean()))
    E = np.asarray(modulus)
    equ = np.asarray(strain)
    terms = np.array([[width*(b**power-a**power)/power for power in (1, 2, 3)]
                      for a, b in zip((-thickness/2, 0.), (0., thickness/2), strict=True)])
    a, b, c = E @ terms
    mid, kappa = np.linalg.solve([[a, b], [b, c]], (E*equ) @ terms[:, :2])
    layer = mesh.material_ids-1
    return float(kappa), E[layer, None]*(mid + kappa*(points[:, :, 2]-z.min()-thickness/2)-equ[layer, None])


def curvature(mesh, displacement):
    x, y, z = mesh.node_xyz_m.T
    length = float(np.ptp(x))
    band = (z == z.max()) & (y == y.min()) & (x >= .25*length) & (x <= .75*length)
    terms = np.polynomial.polynomial.polyfit(x[band]/length, displacement[band, 2], 2)
    return float(-2*terms[2]/length**2)


def summary(result):
    return {"max_displacement_m": float(np.linalg.norm(result.displacement_m, axis=1).max()),
            "max_abs_stress_Pa": float(np.abs(result.stress_Pa).max()),
            "max_abs_elastic_strain": float(np.abs(result.elastic_strain).max()),
            "max_abs_reaction_N": float(np.abs(result.reaction_N).max()),
            "free_force_residual_N": result.max_free_residual_N, "elastic_energy_J": result.energy_J}


def ref_inputs(base, release):
    names = ("ACCEPTED_THERMO_CHEM_HISTORY.npz", "STRUCTURAL_PROCESS_FIELDS.npz", "STRUCTURE_RELEASE_STATE.npz")
    for name in names:
        path = SOURCE/name
        verified_sha(path, release["files"][str(path)])
    original, original_rows, ref = decode_inputs(base)
    split = split_hex8(original, (1, 1, 4))
    mesh, parent = split.mesh, split.parent_index
    require(len(mesh.node_ids) == 882 and len(mesh.element_ids) == 384
            and np.all(np.bincount(parent) == 4)
            and np.array_equal(mesh.axes, original.axes[parent])
            and np.array_equal(mesh.first_active_step, original.first_active_step[parent]),
            "The signed refinement must change only thickness resolution")
    solver = Hex8Reference(mesh)
    points = solver.points.xyz_m
    mesh_fields = ("node_ids", "node_xyz_m", "element_ids", "connectivity", "material_ids", "regions",
                   "axes", "volume_m3", "first_active_step")
    arrays = {k:getattr(mesh, k) for k in mesh_fields}
    arrays.update(gauss_xyz_m=points, parent_element_id=original.element_ids[parent])
    rows, models, reports = [], [], []
    original_point_map = Projection(original, "gauss8")
    cards = (axial_card("existing", [1.4e-9, .50e-9, 1.8e-9, .65e-9], 1.4e-5, .007, .4),
             axial_card("deposit", [2.1e-9, .65e-9, 2.6e-9, .9e-9], 3.9e-5, .025, .32))
    with (np.load(SOURCE/names[0], allow_pickle=False) as h,
          np.load(SOURCE/names[1], allow_pickle=False) as f,
          np.load(SOURCE/names[2], allow_pickle=False) as saved):
        require(len(h["time_s"]) == 149 and np.array_equal(h["connectivity"], original.connectivity)
                and np.array_equal(h["coordinates"], original.node_xyz_m)
                and np.array_equal(h["material_id"], original.material_ids)
                and np.array_equal(h["first_active_step"], original.first_active_step),
                "The accepted process archive does not identify the old structural mesh")
        arrays.update(reference_temperature_K=saved["reference_temperature_K"][parent],
                      reference_alpha=saved["reference_alpha"][parent],
                      birth_temperature_K=saved["birth_temperature_K"][parent],
                      birth_alpha=saved["birth_alpha"][parent],
                      formation_time_s=saved["formation_time_s"][parent],
                      formation_reference_displacement_m=saved["reference_u_m"][parent])
        for i, previous in enumerate(original_rows, 1):
            j = previous["physical_step"]-1
            role = previous["role"]
            k = list(f["names"]).index(role)
            require(Fraction(h["time_s"][j]) == Fraction(previous["physical_time_s"])
                    and h["joint_digests"][j] == previous["joint_sha256"] and h["active"][j].all(),
                    "Source stage has changed clock, state digest or activity")
            path = base/f"structural/hmdl{i:03}.inp"
            verified_sha(path, release["files"][str(path)])
            compliance, exact_eigen = frozen_deck_state(path, original)
            thermal, chemical = f["thermal_strain"][k], f["chemical_strain"][k]
            reference = saved["reference"]
            require(np.max(np.abs(reference+(thermal+chemical)-exact_eigen)) <= 1e-14,
                    "Frozen deck is inconsistent with the accepted reference/thermal/chemical strains")
            # A selected source deck uses point zero within each uniform
            # parent. The executable eigenstrain is copied exactly per child.
            elastic = np.repeat(compliance[parent, None], 8, axis=1)
            eigen = exact_eigen[parent]
            same_steps = h["alpha"][j]
            require(np.ptp(same_steps, axis=1).max() < 1e-13
                    and np.ptp(h["temperature_K"][j]) < 1e-12,
                    "Uniform per-parent laminate transfer cannot represent this material history")
            point_T = original_point_map.temperatures(h["temperature_K"][j])[:, 0]
            direct = np.array([cards[mid-1].compliance(T, alpha) for mid, T, alpha in
                               zip(original.material_ids, point_T, same_steps[:, 0], strict=True)])
            np.testing.assert_allclose(compliance, direct, rtol=5e-14, atol=0.)
            arrays.update({f"temperature_K_{i}":split.interpolate_nodes(h["temperature_K"][j]),
                           f"alpha_{i}":same_steps[parent], f"thermal_strain_history_{i}":thermal[parent],
                           f"chemical_strain_history_{i}":chemical[parent], f"exact_native_eigenstrain_{i}":eigen,
                           f"compliance_local_{i}":elastic})
            require(np.array_equal(original_point_map.xyz_m, f["gauss_xyz_m"]),
                    "The accepted histories and original Gauss order differ")
            live = np.ones(len(parent), dtype=bool)
            extent = np.ptp(mesh.node_xyz_m, axis=0)
            fixtures = ({"face":"all","dofs":["UX","UY","UZ"]},) if i == 1 else axial_gauge(float(extent[0]), float(extent[1]))
            prescribed = legacy_mechanics().prescribed
            fixed = prescribed(mesh_for_apdl(mesh), np.ones(len(mesh.node_ids), dtype=bool), fixtures)
            existing_fixed = prescribed(mesh_for_apdl(original), np.ones(len(original.node_ids), dtype=bool), fixtures)
            require(existing_fixed == {int(d):v for d,v in previous["fixed"].items()},
                    "Physical supports or release gauge differ from the frozen laminate")
            bbar_result = solver.solve(live, fixed, elastic, eigen, formulation="BBAR")
            full = solver.solve(live, fixed, elastic, eigen, formulation="FULL")
            for prefix, result in (("", bbar_result), ("full_", full)):
                arrays.update({f"{prefix}u_{i}":result.displacement_m,
                               f"{prefix}stress_{i}":result.stress_Pa.mean(axis=1),
                               f"{prefix}elastic_{i}":result.elastic_strain.mean(axis=1),
                               f"{prefix}reaction_{i}":result.reaction_N,
                               f"{prefix}stress_gauss_{i}":result.stress_Pa,
                               f"{prefix}elastic_gauss_{i}":result.elastic_strain})
            report = {"event":previous["event_id"], "physical_time_s":previous["physical_time_s"],
                      "joint_sha256":previous["joint_sha256"], "source_deck_sha256":sha_file(path),
                      "bbar":summary(bbar_result), "full_integration":summary(full)}
            row = previous | {"active":live.tolist(), "fixed":{str(d):v for d,v in fixed.items()}}
            if "beam_reference" in previous:
                spec = previous["beam_reference"]
                old_kappa, old_stress = beam_reference(original, compliance, exact_eigen, ref["gauss_xyz_m"])
                np.testing.assert_allclose(old_kappa, spec["curvature_per_m"], rtol=1e-12)
                np.testing.assert_allclose(old_stress, ref[f"beam_gauss_{i}"], atol=1e-6, rtol=1e-12)
                _, beam = beam_reference(mesh, compliance[parent], eigen, points)
                arrays[f"beam_gauss_{i}"], arrays[f"beam_mean_{i}"] = beam, beam.mean(axis=1)
                x = points[:, :, 0]
                mask = (x >= .28*extent[0]) & (x <= .72*extent[0])
                for label, result in (("bbar", bbar_result), ("full_integration", full)):
                    kappa = curvature(mesh, result.displacement_m)
                    stress_error = float(np.abs(result.stress_Pa[:, :, 0][mask]-beam[mask]).max()/spec["stress_scale_Pa"])
                    curv_error = abs((kappa-spec["curvature_per_m"])/spec["curvature_per_m"])
                    report[label].update(curvature_per_m=kappa, beam_curvature_relative=curv_error,
                                         beam_point_Sxx_relative=stress_error, central_points=int(mask.sum()))
                    if label == "bbar":
                        require(stress_error <= spec["central_Sxx_relative_limit"]
                                and curv_error <= spec["curvature_relative_limit"],
                                "Independent refined B-bar reference fails the unchanged beam gate")
            else:
                require(np.array_equal(bbar_result.displacement_m, np.zeros_like(bbar_result.displacement_m))
                        and np.allclose(bbar_result.stress_Pa, full.stress_Pa, rtol=0, atol=1e-8),
                        "The fully clamped refined references must have the same constitutive response")
            rows.append(row)
            models.append(render_model(mesh, SimpleNamespace(mechanical_active=live, fixed=fixed,
                           compliance_local=elastic, reference_strain=eigen,
                           thermal_strain=np.zeros_like(eigen), chemical_strain=np.zeros_like(eigen))))
            reports.append(report)
    return mesh, arrays, rows, models, reports


def compare_refined(raw, mesh, row, refs, number):
    fields, errors = native_checks.compare_stage(raw, mesh, row, refs, number)
    errors["same_mesh_BBAR_max_abs"] = errors.pop("independent_HEX8_max_abs")
    require(all(value <= TOLERANCE[key] for key, value in errors["same_mesh_BBAR_max_abs"].items()),
            f"Native response differs from the same-mesh B-bar reference: {errors['same_mesh_BBAR_max_abs']}")
    errors["same_mesh_FULL_max_abs"] = {key:float(np.abs(data-refs[f"full_{stem}_{number}"]).max())
        for key, stem, data in (("displacement_m","u",fields.u), ("stress_Pa","stress",fields.stress),
                                ("elastic_strain","elastic",fields.elastic), ("reaction_N","reaction",fields.reactions))}
    return fields, errors


def execution_bytes(base):
    return coordinate.edit(coordinate.engine_bytes(base).decode("utf-8"), (
        ("from ansys_simulation_agent.apdl_platform_phase5_followup.native_checks import compare_stage",
         "from ansys_simulation_agent.apdl_platform_phase5_followup.refined_laminate import compare_refined as compare_stage"),
    ), ENGINE)


def worker_bytes(pin):
    return coordinate.edit(coordinate.worker_bytes(pin).decode("utf-8"), (
        ("from ansys_simulation_agent.apdl_platform_phase5_followup.native_checks import compare_stage",
         "from ansys_simulation_agent.apdl_platform_phase5_followup.refined_laminate import compare_refined as compare_stage"),
        ('    response = {"header":head,"readback":readback}',
         '''    _, (_, ds, de, _) = reader.open_result(dpf, server, rst)
    from ansys_simulation_agent.apdl_platform_phase6.solid_reference import recover_gauss
    from ansys_simulation_agent.apdl_platform_phase5.native import TOLERANCE
    errors = {key: float(np.max(np.abs(recover_gauss(reader.entity_data(field, mesh.element_ids, 8, 6)) -
                                      reference[f"{name}_gauss_{number}"])))
              for key, name, field in (("stress_Pa", "stress", ds), ("elastic_strain", "elastic", de))}
    require(all(value <= TOLERANCE[key] for key, value in errors.items()),
            f"Native reconstructed Gauss fields differ from the same-mesh B-bar reference: {errors}")
    readback["same_mesh_BBAR_gauss_max_abs"] = errors
    response = {"header":head,"readback":readback}'''),
    ), coordinate.WORKER)


def request(root, release):
    return native_suite.request(root, release) | {"coordinate_policy":coordinate.POLICY,
             "previous_laminate_release_sha256":BASE_SHA, "refinement":REFERENCE}


def verify(root):
    release = native_suite.verify(root)
    require(root.name == NAME and release["coordinate_policy"] == coordinate.POLICY
            and release["reference_formulation"] == REFERENCE and release["execution_engine"] == ENGINE
            and release["previous_laminate_release_sha256"] == BASE_SHA, "Unknown refined laminate release")
    pins = release["files"]
    require((root/ENGINE).read_bytes() == execution_bytes((root/native_suite.ENGINE).read_bytes())
            and (root/coordinate.WORKER).read_bytes() == worker_bytes(
                pins[str(Path(structural_dpf.__file__).resolve())]), "Refined release executable differs")
    mesh, rows, _ = decode_inputs(root)
    require((len(mesh.element_ids), len(mesh.node_ids)) == (384, 882)
            and [s["physical_time_s"] for s in rows] == ["37/5", "37/5", "149/5"]
            and [s["role"] for s in rows] == ["BEFORE_RELEASE", "AFTER_RELEASE", "FINAL_RELEASED"]
            and rows[0]["joint_sha256"] == rows[1]["joint_sha256"] and rows[0]["fixed"] != rows[1]["fixed"]
            and all(s["beam_reference"]["central_Sxx_relative_limit"] == .17
                    and s["beam_reference"]["curvature_relative_limit"] == .12 for s in rows[1:]),
            "Geometry, same-clock release identity, state source or frozen scientific limits changed")
    return release


def build():
    smp.configure()
    base, root = smp.CANDIDATES/BASE, smp.CANDIDATES/NAME
    require(not root.exists(), "Use a new candidate publication")
    verified_sha(base/"OFFLINE_RELEASE.json", BASE_SHA)
    previous = coordinate.verify(base)
    mesh, arrays, rows, models, reports = ref_inputs(base, previous)
    master = driver(mesh, [SimpleNamespace(mechanical_active=np.array(r["active"]),
                         fixed={int(i):v for i,v in r["fixed"].items()}, role=r["role"]) for r in rows])
    root.mkdir(exist_ok=False)
    (root/"structural").mkdir()
    (root/"config").mkdir()
    for relative in ("atomic_ack.py", "config/ack_case.toml", native_suite.ENGINE):
        shutil.copyfile(base/relative, root/relative)
    (root/"batch_entry.py").write_text(ENTRY, encoding="ascii", newline="\n")
    (root/ENGINE).write_bytes(execution_bytes((root/native_suite.ENGINE).read_bytes()))
    pins = previous["files"].copy()
    (root/coordinate.WORKER).write_bytes(worker_bytes(pins[str(Path(structural_dpf.__file__).resolve())]))
    for k, lines in enumerate([master+["/EXIT,NOSAVE"], *models]):
        name = "structural_batch.inp" if k == 0 else f"hmdl{k:03}.inp"
        (root/"structural"/name).write_text("\n".join(lines)+"\n", encoding="ascii", newline="\n")
    atomic_npz(root/"REFERENCE.npz", **arrays)
    study = {"source": "FROZEN_149_FRAME_SYNTHETIC_HISTORY", "reference": REFERENCE,
             "nodes":len(mesh.node_ids), "elements":len(mesh.element_ids), "volume_m3":float(mesh.volume_m3.sum()),
             "events":reports, "gauss_trilinear_reproduction_abs":check_gauss_recovery(),
             "transfer":"Exact original parent INISTATE and compliance, no spatial smoothing",
             "beam_point_mask_scaled_x":[.28,.72], "beam_stress_scale_origin":"UNCHANGED_COORDINATE_R2"}
    write_json(root/"STRUCTURAL_PROBE_PLAN.json", {"stages":rows, "study":study})
    source = PROJECT/"src/ansys_simulation_agent/apdl_platform_phase6"
    for path in (*root.rglob("*"), Path(__file__).resolve(), source/"solid_reference.py",
                 source/"subcells.py", base/"OFFLINE_RELEASE.json"):
        if path.is_file():
            pins[str(path)] = sha_file(path)
    label = "APDL_PHASE5_LAMINATE_Z4_20261203"
    release = previous | {"case_id":root.name, "scope":label+"_SINGLE_RUN", "version":label+"_R3",
                          "previous_laminate_release_sha256":BASE_SHA, "reference_formulation":REFERENCE,
                          "execution_engine":ENGINE, "files":pins}
    write_json(root/"OFFLINE_RELEASE.json", release)
    write_json(root/"SINGLE_RUN_REQUEST.json", request(root, verify(root)))
    return root


def entry(root):
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--native-structure", action="store_true")
    cli.add_argument("--approval-file")
    cli.add_argument("--approval-sha256")
    cli.add_argument("--evidence-root")
    args = cli.parse_args()
    root = project_path(root)
    smp.configure(root)
    release = verify(root)
    if args.plan:
        result = request(root, release)
        require(result == read_json(root/"SINGLE_RUN_REQUEST.json"), "Approval request differs from the signed release")
    else:
        grant = smp.approved_grant(root, release, args.approval_file, args.approval_sha256)
        require(grant.get("production_closeout_policy") == release["closeout_policy"]["name"]
                and grant.get("source_acceptance_policy") == release["source_acceptance_policy"]
                and grant.get("coordinate_policy_approval") == coordinate.POLICY and args.evidence_root,
                "Approval must bind the signed closeout, source and coordinate policies")
        spec = importlib.util.spec_from_file_location("signed_refined_laminate", root/ENGINE)
        engine = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(engine)
        with smp.launch_lock():
            result = engine.run(root, release, grant, smp.Evidence(project_path(args.evidence_root)))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    return 0 if args.plan or result["status"] == "NATIVE_STRUCTURE_AND_CLOSEOUT_VERIFIED" else 2
