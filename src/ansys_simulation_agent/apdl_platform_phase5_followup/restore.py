"""Recover the Phase 5 fixture's elastic state using the actual R1 checkpoint."""

from contextlib import closing

import numpy as np

from ansys_simulation_agent.apdl_bpr_r2.reader import protected_input
from ansys_simulation_agent.apdl_bpr_r3.worker import result_header
from ansys_simulation_agent.apdl_platform.paths import PROJECT
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase5.checkpoint import restore
from ansys_simulation_agent.apdl_platform_phase5.fixtures import mechanics_fixture
from ansys_simulation_agent.apdl_platform_phase5.history import matching_mesh
from ansys_simulation_agent.apdl_platform_phase5.native import (
    TOLERANCE, audit_commands, compare_apdl, decode_inputs, driver, mesh_for_apdl, render_model, stage_for_apdl,
)
from ansys_simulation_agent.apdl_platform_smp.evidence import read_json


PHASE5 = PROJECT / "results/apdl_platform_phase5/20261202"
NATIVE = PHASE5 / "native_closeout"
R1 = PROJECT / "results/apdl_smp_candidates/apdl_phase5_gauss8_structure_probe_20261202"
R1_RELEASE = "RETIRED_NOT_A_PUBLIC_INPUT"


def read_native_checkpoint(cli, root, row, reference, mesh, archive):
    from windows_path_guard import RootLease

    rst, db, exported = (root/name for name in ("hist001.rst", "hist001.db", "hs001.txt"))
    for path in (rst, db, exported):
        verified_sha(path, archive["files"]["native_results/" + path.name]["sha256"])
    dpf, server, reader = cli.dpf_reader()
    try:
        with closing(RootLease(root)) as lease, protected_input(lease, rst, 8*1024**2):
            header = result_header(rst)
            require((header["PrecKey"], header["nnod"], header["nelm"], header["nsets"]) == (0, 18, 4, 1),
                    "Unexpected R1 frozen checkpoint metadata")
            actual, _ = compare_apdl(exported.read_bytes(), mesh, row, reference, 1)
            stage = stage_for_apdl(np.asarray(row["active"]), {int(k): v for k, v in row["fixed"].items()})
            agreement = reader.read_history_result(dpf, server, rst, mesh_for_apdl(mesh), stage, actual)
    finally:
        server.shutdown()
    return actual, agreement


def mean_error(reconstructed, actual):
    return {
        "displacement_m": float(np.max(np.abs(reconstructed.displacement_m - actual.u))),
        "stress_Pa": float(np.max(np.abs(reconstructed.stress_Pa.mean(axis=1) - actual.stress))),
        "elastic_strain": float(np.max(np.abs(reconstructed.elastic_strain.mean(axis=1) - actual.elastic))),
        "reaction_N": float(np.max(np.abs(reconstructed.reaction_N - actual.reactions))),
    }


def verify_errors(errors):
    require(all(value <= TOLERANCE[key] for key, value in errors.items()), "Elastic reconstruction differs from R1")


def check(output, cli):
    offline = read_json(PHASE5 / "PHASE5_FILES_SHA256.json")["files"]
    verified_sha(R1 / "OFFLINE_RELEASE.json", R1_RELEASE)
    verified_sha(R1 / "STRUCTURAL_PROBE_PLAN.json", offline[(R1 / "STRUCTURAL_PROBE_PLAN.json").relative_to(PROJECT).as_posix()])
    verified_sha(R1 / "REFERENCE.npz", offline[(R1 / "REFERENCE.npz").relative_to(PROJECT).as_posix()])
    archive = read_json(NATIVE / "PHASE5_NATIVE_ARCHIVE_INDEX.json")
    prior = read_json(NATIVE / "PHASE5_NATIVE_CLOSEOUT_SHA256.json")
    verified_sha(NATIVE / "PHASE5_NATIVE_ARCHIVE_INDEX.json",
                 prior["files"][(NATIVE / "PHASE5_NATIVE_ARCHIVE_INDEX.json").relative_to(PROJECT).as_posix()])
    mesh, rows, reference = decode_inputs(R1)
    source, controller = mechanics_fixture()
    matching_mesh(source.mesh, mesh)
    state = PHASE5 / "cli_example/state_000001.npz"
    pin = offline[state.relative_to(PROJECT).as_posix()]
    first = source.frame(1)
    second = source.frame(2)
    parent = restore(state, pin, controller, first)
    native, agreement = read_native_checkpoint(cli, NATIVE / "native_results", rows[0], reference, mesh, archive)
    parent_errors = mean_error(parent, native)
    verify_errors(parent_errors)
    require(rows[0]["joint_sha256"] == first.joint_sha256 and
            rows[1]["joint_sha256"] == rows[2]["joint_sha256"] == second.joint_sha256,
            "Prior native stages do not identify the accepted Phase 4 states")

    # The published binary carries nodal displacements and reactions. The
    # independently stored sidecar carries the reference and material-point
    # history not represented by an elemental-nodal RST.
    controller.state.arrays["displacement_m"][:] = native.u
    controller.state.arrays["reaction_N"][:] = native.reactions
    recovered_events = []
    resumed = controller.advance(second, event_sink=recovered_events.extend)
    sides = [event for event in recovered_events if event.role in ("BEFORE_RELEASE", "AFTER_RELEASE")]
    require(len(sides) == 2 and sides[0].time_s == sides[1].time_s == second.right_s
            and sides[0].fixed != sides[1].fixed and controller.state.released,
            "Release history collapsed distinct structural events")

    _, continuous = mechanics_fixture()
    continuous.advance(first)
    whole = continuous.advance(second)
    difference = {key: float(np.nanmax(np.abs(a.astype(float)-continuous.state.arrays[key].astype(float)), initial=0.))
                  for key, a in controller.state.arrays.items() if a.dtype.kind in "fui"}
    require(all(value == 0 for value in difference.values()) and np.array_equal(whole.displacement_m, resumed.displacement_m)
            and all(np.array_equal(a, continuous.state.arrays[k], equal_nan=a.dtype.kind == "f")
                    for k, a in controller.state.arrays.items()), "Continuous and recovered states differ")

    models, events = [], []
    for slot, event in enumerate(sides, 1):
        prior_id = slot+1
        original = NATIVE / "native_results" / f"hs{prior_id:03}.txt"
        verified_sha(original, archive["files"]["native_results/" + original.name]["sha256"])
        actual, _ = compare_apdl(original.read_bytes(), mesh, rows[prior_id-1], reference, prior_id)
        errors = mean_error(event, actual)
        verify_errors(errors)
        input_lines = render_model(mesh, event)
        command_bytes = ("\n".join(input_lines)+"\n").encode("ascii")
        same = command_bytes == (R1 / "structural" / f"hmdl{prior_id:03}.inp").read_bytes()
        require(same, "Recovered structural input differs from the continuous slot")
        name = f"hmdl{slot:03}.inp"
        with (output/name).open("xb") as stream:
            stream.write(command_bytes)
        models.append(input_lines)
        events.append({"structural_event_id": f"{event.step:06d}_{event.role}", "clock_s": str(event.time_s),
                       "stage": slot, "continued_source_R1_stage": prior_id, "accepted_thermo_commit_sha256": second.joint_sha256,
                       "input_sha256": sha_file(output/name), "input_identical_to_R1": same,
                       "matched_fields_against_actual_R1": errors})
    require(len({event["structural_event_id"] for event in events}) == 2, "Structural publication identity collision")
    commands = driver(mesh, sides) + ["/EXIT,NOSAVE"]
    audit_commands(commands, models)
    filename = output/"RESUME_TWO_EVENTS_DRAFT.inp"
    with filename.open("xb") as stream:
        stream.write(("\n".join(commands)+"\n").encode("ascii"))
    return {"verification": "OFFLINE_STATE_RECONSTRUCTION_BACKED_BY_R1_NATIVE_DB_RST", "new_MAPDL": 0,
            "native_resume_verified": False, "native_multiframe_restart_used": False,
            "checkpoint": {"restored_time_s": str(first.right_s), "accepted_thermo_commit_sha256": first.joint_sha256,
                           "sidecar_sha256": pin, "R1_DB_sha256": archive["files"]["native_results/hist001.db"]["sha256"],
                           "R1_RST_sha256": archive["files"]["native_results/hist001.rst"]["sha256"],
                           "DPF_readback_agreement": agreement, "reconstructed_against_R1_endpoint": parent_errors},
            "full_state_abs_differences": difference, "event_sequence": events, "unsigned_master": filename.name,
            "remaining_native_solves_if_approved": 2}
