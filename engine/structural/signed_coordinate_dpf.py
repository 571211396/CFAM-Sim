"""Structural DPF payloads on the production resident reader and nested Job."""

from contextlib import ExitStack, closing
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    sys.path.insert(0, str(Path(os.environ["CFAM_HOME"]) / "src"))

import numpy as np

from ansys_simulation_agent.apdl_bpr_r3.channel import (
    atomic_json, held_checkpoint, packet, prefix, read_packet, unpack_message,
)
from ansys_simulation_agent.apdl_bpr_r3.resident import READ_SECONDS, ResidentReader
from ansys_simulation_agent.apdl_bpr_r3.worker import result_header, trace
from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_platform_phase3.replay import GAUSS8, shape_weights
from ansys_simulation_agent.apdl_platform_phase5.native import decode_inputs, mesh_for_apdl, stage_for_apdl
from ansys_simulation_agent.apdl_platform_production.production_closeout import SOLVER
from ansys_simulation_agent.apdl_platform_phase6.native_structure import compare_stage, gauss_readback
from ansys_simulation_agent.apdl_platform_phase5_followup.equivalence import PAIR_LIMITS, raw_fields


CHECKPOINT_EXTENSIONS = {"plan": "json", "reference": "npz", "export": "txt", "db": "db", "rst": "rst"}


class StructuralReader(ResidentReader):
    def __init__(self, monitor, count):
        super().__init__(monitor, maximum_requests=count+1, worker=Path(__file__).resolve())

    def check_stage(self, step, files, stage_deadline):
        self.require_alive()
        deadline = min(stage_deadline, time.monotonic()+READ_SECONDS)
        require(time.monotonic() < deadline, "No time left for protected structural DPF verification")
        self._send("CHECK_STRUCTURE", step=step, files=files)
        answer = self._wait("CHECK_STRUCTURE", deadline)
        require(answer["step"] == step and answer["files"] == files and answer["header"]["PrecKey"] == 0,
                "DPF returned a different result identity")
        self.require_alive()
        self.log("STRUCTURAL_DPF_VERIFIED", structural_stage=step, rst_sha256=files["rst"]["sha256"])
        return {name: answer[name] for name in ("header", "readback", "continuous_R2_DPF_max_abs",
                                               "beam_central_gauss_Sxx_relative") if name in answer}


def check_checkpoint(dpf, server, work, number, paths):
    import audit_structural_rst as reader

    mesh, rows, reference = decode_inputs(work)
    require(1 <= number <= len(rows), "Structural checkpoint is outside the signed events")
    row = rows[number-1]
    require(row["native_stage"] == number, "Structural checkpoint sequence differs")
    stage = stage_for_apdl(np.asarray(row["active"]), {int(k): v for k, v in row["fixed"].items()})
    rst = paths["rst"]
    head = result_header(rst)
    require((head["PrecKey"], head["nsets"], head["nnod"], head["nelm"]) ==
            (0, 1, len(np.unique(mesh.connectivity[stage.active])), int(stage.active.sum())),
            "The binary64 RST does not match the active structure or native result-set count")
    fields, _ = compare_stage(paths["export"].read_bytes(), mesh, row, reference, number)
    from ansys_simulation_agent.apdl_platform_phase5_followup.coordinate_identity import read_history_result
    readback = read_history_result(reader, dpf, server, rst, mesh, stage, fields)
    readback["same_mesh_BBAR_gauss_max_abs"] = gauss_readback(reader, dpf, server, rst, mesh, stage, reference, number)
    response = {"header":head,"readback":readback}
    if row["comparison"] == "R2_ELASTIC_RECONSTRUCTION":
        prior = paths["continuous"]
        require(result_header(prior) == head, "Continuous and reconstructed RST header differs")
        a = raw_fields(reader, dpf, server, prior, mesh, sorted(stage.fixed))
        b = raw_fields(reader, dpf, server, rst, mesh, sorted(stage.fixed))
        pair = {k: float(np.max(np.abs(a[k]-b[k]))) for k in PAIR_LIMITS}
        require(all(pair[k] <= limit for k, limit in PAIR_LIMITS.items()),
                f"Recovered RST does not reproduce the continuous R2 fields: {pair}")
        response["continuous_R2_DPF_max_abs"] = pair
    if "beam_reference" in row:
        _, (_, stress, _, _) = reader.open_result(dpf, server, rst)
        corners = reader.entity_data(stress, mesh.element_ids, 8, 6)
        values = np.einsum("qi,ei->eq",shape_weights(GAUSS8),corners[:,:,0])
        x = reference["gauss_xyz_m"][:,:,0]
        length = float(np.ptp(mesh.node_xyz_m[:,0]))
        central = (x>=.28*length) & (x<=.72*length)
        spec = row["beam_reference"]
        error = float(np.max(np.abs(values[central]-reference[f"beam_gauss_{number}"][central]))
                      / spec["stress_scale_Pa"])
        require(error <= spec["central_Sxx_relative_limit"],
                "DPF structural stress exceeds the frozen layer-theory limit on common quadrature coordinates")
        response["beam_central_gauss_Sxx_relative"] = error
    return response


def serve(work, token, maximum_requests):
    from ansys_simulation_agent.apdl_platform_smp import runner as smp
    from ansys_simulation_agent.apdl_platform_phase5.mechanics import legacy_mechanics
    from ansys.dpf import core as dpf

    sys.path.insert(0, str(smp.PATH_GUARD))
    legacy_mechanics()
    from windows_path_guard import RootLease

    tag = prefix(token)
    server = dpf.start_local_server(
        ansys_path=str(SOLVER.parents[3]), config=dpf.AvailableServerConfigs.InProcessServer,
        as_global=False, use_docker_by_default=False, use_pypim_by_default=False,
        context=dpf.AvailableServerContexts.entry,
    )
    stopped = False
    try:
        require(server.version == "9.1" and server.context == dpf.AvailableServerContexts.entry,
                "The structural reader requires the production DPF 9.1 Entry context")
        with closing(RootLease(work)) as lease:
            def reply(sequence, state, **fields):
                atomic_json(packet(work, tag, sequence, "reply"), {
                    "token":token, "sequence":sequence, "state":state, "pid":os.getpid(), **fields,
                })
            reply(0, "INITIALIZED", dpf_version=server.version, context="ENTRY")
            for sequence in range(1, maximum_requests+1):
                request = packet(work, tag, sequence, "req")
                while not request.exists():
                    time.sleep(.04)
                raw, _ = read_packet(lease, request)
                msg = unpack_message(raw,token,sequence)
                if msg.get("command") == "STOP" and set(msg) == {"token","sequence","command"}:
                    server.release()
                    stopped = True
                    reply(sequence, "SERVER_RELEASED")
                    return
                require(set(msg) == {"token","sequence","command","step","files"}
                        and msg["command"] == "CHECK_STRUCTURE" and type(msg["step"]) is int
                        and msg["step"] == sequence, "Unexpected structural DPF request")
                bindings = msg["files"]
                extensions = CHECKPOINT_EXTENSIONS | ({"continuous":"rst"} if "continuous" in bindings else {})
                require(set(bindings) == set(extensions)
                        and bindings["plan"]["name"] == "STRUCTURAL_PROBE_PLAN.json"
                        and bindings["reference"]["name"] == "REFERENCE.npz"
                        and bindings["rst"]["name"] == f"hist{sequence:03}.rst"
                        and bindings["db"]["name"] == f"hist{sequence:03}.db"
                        and bindings["export"]["name"] == f"hs{sequence:03}.txt"
                        and ("continuous" not in bindings or bindings["continuous"]["name"] == f"continu{sequence:03}.rst"),
                        "Unexpected structural DPF source set")
                with ExitStack() as inputs:
                    paths = {name: inputs.enter_context(held_checkpoint(lease, bindings[name], suffix))
                             for name,suffix in extensions.items()}
                    result = check_checkpoint(dpf, server, work, sequence, paths)
                reply(sequence, "CHECK_STRUCTURE", step=sequence, files=bindings, **result)
    finally:
        if not stopped:
            server.release()
    raise RuntimeError("Structural DPF request quota exhausted without a STOP")


if __name__ == "__main__":
    trace("STRUCTURAL_DPF_PYTHON_ENTER", interpreter=sys.executable)
    serve(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
