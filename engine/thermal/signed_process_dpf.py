"""A resident DPF 9.1 Entry server. This process never launches MAPDL."""

from contextlib import closing, ExitStack
import json
import os
from pathlib import Path
import struct
import sys
import time


def trace(stage, **details):
    print(json.dumps({"event": stage, "monotonic_ns":time.monotonic_ns(), "pid":os.getpid(),
                      **details}, ensure_ascii=True, allow_nan=False), flush=True)


def result_header(path):
    # Same standard/RTH integer records and PrecKey interpretation as the pinned
    # V31 thermal_result_precision.result_header. It has no plotting dependency.
    with path.open("rb") as stream:
        fields = struct.unpack("<186i", stream.read(186*4))
    int_record = -2147483648
    if (fields[:3] != (100, int_record, 12) or fields[102] != 100
            or fields[103:106] != (80, int_record, 12) or fields[185] != 80):
        raise ValueError("Unrecognized RTH integer header")
    p = fields[105:185]
    if p[30] not in (0,1,2) or p[8] < 1:
        raise ValueError("Unrecognized RTH precision or set count")
    return {"PrecKey":p[30], "element_result_bits":64 if p[30] == 0 else 32,
            "nodal_DOF_bits":32 if p[30] == 2 else 64, "nnod":p[2], "nelm":p[6], "nsets":p[8]}


def result_payload(dpf, server, source, precision_key):
    import numpy as np
    from ansys_simulation_agent.apdl_bpr_r2.reader import MAX_HEADER_BYTES, MAX_NODES

    head = result_header(source)
    if (head["PrecKey"], head["nsets"]) != (precision_key, 1) or not 0 < head["nnod"] <= MAX_NODES:
        raise ValueError("Unexpected native RTH precision, set count or node count")
    trace("RTH_HEADER_OK", input=source.name, header=head)
    trace("DPF_DECODE_BEGIN", input=source.name)
    model = dpf.Model(dpf.DataSources(str(source), server=server), server=server)
    try:
        support = model.metadata.time_freq_support
        times = support.time_frequencies
        operator = model.results.temperature()
        fields = operator.eval()
        if (list(times.scoping.ids) != [1] or len(times.data) != 1 or len(fields) != 1
                or fields.get_label_space(0) != {"time": 1} or support.n_sets != 1
                or support.get_cumulative_index(step=0, substep=0) != 0):
            raise ValueError("Unexpected result set, load step or substep")
        field = fields[0]
        raw_ids, values = np.asarray(field.scoping.ids), np.asarray(field.data)
        order = np.argsort(raw_ids)
        ids = np.asarray(raw_ids[order], dtype="<i8")
        if (field.location != dpf.locations.nodal or values.dtype.kind != "f" or values.dtype.itemsize != 8
                or values.shape != ids.shape or not np.array_equal(ids,np.arange(1,head["nnod"]+1))
                or not np.isfinite(values).all()):
            raise ValueError("Invalid DPF nodal temperature data")
        metadata = {**head, "dpf_version":server.version, "result_set":1, "load_step":1, "substep":1,
                    "native_time_s":float(times.data[0]),
                    "DPF_original_node_order_is_ASCENDING": bool(np.array_equal(raw_ids, ids))}
        from ansys_simulation_agent.apdl_platform_phase6.native_release import process_mesh_proof
        metadata.update(process_mesh_proof(model, source, Path(__file__).resolve().parent, "__BOUND_MESH_SHA256__"))
        header = json.dumps(metadata, separators=(",", ":"), allow_nan=False).encode("ascii")
        if len(header) >= MAX_HEADER_BYTES:
            raise ValueError("DPF payload metadata exceeded the bound")
        data = header+b"\n"+ids.tobytes()+values[order].astype("<f8", copy=False).tobytes()
        del field, fields, operator, support, times
        trace("DPF_DECODE_END", input=source.name)
    finally:
        trace("DPF_STREAM_RELEASE_BEGIN", input=source.name)
        model.metadata.release_streams()
        trace("DPF_STREAM_RELEASE_END", input=source.name)
    return data


def serve(work, token, maximum_requests):
    trace("MODULE_IMPORT_BEGIN")
    trace("NUMPY_IMPORT_BEGIN")
    import numpy
    trace("NUMPY_IMPORT_END", version=numpy.__version__)
    trace("PYDPF_IMPORT_BEGIN")
    from ansys.dpf import core as dpf
    trace("PYDPF_IMPORT_END")
    from ansys_simulation_agent.apdl_bpr_r3.channel import (
        atomic_bytes, atomic_json, held_checkpoint, packet, prefix, read_packet, unpack_message,
    )
    from ansys_simulation_agent.apdl_platform.paths import RESULTS

    sys.path.insert(0, str(Path(os.environ["CFAM_HOME"])/"engine"))
    from windows_path_guard import RootLease

    trace("MODULE_IMPORT_END", numpy_version=numpy.__version__,
          optional_plot_modules=[name for name in ("pyvista","matplotlib.font_manager") if name in sys.modules])
    tag = prefix(token)
    trace("DPF_SERVER_ENTRY_INIT_BEGIN")
    server = dpf.start_local_server(ansys_path=str(__import__("ansys_simulation_agent.portable",fromlist=["ANSYS"]).ANSYS),
                                   config=dpf.AvailableServerConfigs.InProcessServer, as_global=False,
                                   use_docker_by_default=False, use_pypim_by_default=False,
                                   context=dpf.AvailableServerContexts.entry)
    trace("DPF_SERVER_ENTRY_INIT_END", dpf_version=server.version)
    if server.version != "9.1" or server.context != dpf.AvailableServerContexts.entry:
        raise RuntimeError("DPF must use the pinned DPF 9.1 Entry context")
    with closing(RootLease(work)) as lease:
        atomic_json(packet(work,tag,0,"reply"),{"token":token,"sequence":0,"state":"INITIALIZED",
                    "pid":os.getpid(),"dpf_version":server.version,"context":"ENTRY"})
        for sequence in range(1,maximum_requests+1):
            request = packet(work,tag,sequence,"req")
            while not request.exists():
                time.sleep(.04)
            lease.verify_parent(lease.handle,lease.root)
            raw,_ = read_packet(lease,request)
            msg = unpack_message(raw,token,sequence)
            response = packet(work,tag,sequence,"reply")
            trace("REQUEST_RECEIVED", sequence=sequence, command=msg.get("command"))
            if msg.get("command") == "STOP" and set(msg) == {"token","sequence","command"}:
                trace("DPF_SERVER_RELEASE_BEGIN")
                server.release()
                trace("DPF_SERVER_RELEASE_END")
                atomic_json(response,{"token":token,"sequence":sequence,"state":"SERVER_RELEASED","pid":os.getpid()})
                return
            required = {"token","sequence","command","rth","db","precision_key"}
            if (set(msg) != required or msg["command"] != "READ" or type(msg["precision_key"]) is not int
                    or msg["precision_key"] not in (0,1)):
                raise ValueError("Invalid resident DPF request")
            with ExitStack() as inputs:
                trace("INPUT_VERIFY_BEGIN", sequence=sequence)
                source = inputs.enter_context(held_checkpoint(lease,msg["rth"],"rth"))
                if msg["db"] is not None:
                    inputs.enter_context(held_checkpoint(lease,msg["db"],"db"))
                trace("INPUT_VERIFY_END", sequence=sequence)
                body = result_payload(dpf,server,source,msg["precision_key"])
                trace("PAYLOAD_PUBLISH_BEGIN", sequence=sequence)
                atomic_bytes(packet(work,tag,sequence,"bin"),body)
            atomic_json(response,{"token":token,"sequence":sequence,"state":"READ",
                                  "pid":os.getpid(),"rth":msg["rth"],"db":msg["db"]})
            trace("PAYLOAD_PUBLISH_END", sequence=sequence)
    raise RuntimeError("Resident DPF request quota exhausted without a STOP")


if __name__ == "__main__":
    trace("PYTHON_ENTER", interpreter=sys.executable, base_interpreter=sys._base_executable)
    candidate = Path(__file__).resolve().parent
    sys.path.insert(0, str(Path(os.environ["CFAM_HOME"]) / "src"))
    serve(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
    trace("PYTHON_RETURN")
