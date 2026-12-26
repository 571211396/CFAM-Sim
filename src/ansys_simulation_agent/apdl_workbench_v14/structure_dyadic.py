"""Write the signed structural coordinates using exact binary arithmetic."""

from io import BytesIO
import math
from pathlib import Path
import shutil

import numpy as np

from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase5_followup import coordinate_identity, coordinate_release
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.evidence import read_closed
from ansys_simulation_agent.apdl_workbench import project

from . import release, structure, structure_live


PREFIX = structure.PREFIX + "dyadic_"
POLICY = "WB14_STRUCTURE_BINARY64_NODE_INPUT_WITH_PRE_SOLVE_CHECK_V1"
ENTRY = structure.ENTRY.replace("apdl_workbench_v14.structure import entry",
                                "apdl_workbench_v14.structure_dyadic import entry")
STATIC_FILES = (*structure_live.MODEL_FILES, *structure_live.READER_FILES)
ENGINE = structure_live.ENGINE


def dyadic_expression(value):
    fraction, exponent = math.frexp(value)
    mantissa = int(math.ldexp(abs(fraction), 53))
    upper, lower = divmod(mantissa, 1 << 26)
    shift = exponent - 53
    first = max(shift, -1022)
    expression = f"{('-' if value < 0 else '')}({upper}*67108864+{lower})*(2**({first}))"
    if shift != first:
        expression += f"*(2**({shift-first}))"
    return expression


def nodal_input(lines, mesh, row):
    live_nodes = np.unique(mesh.connectivity[np.asarray(row["active"], dtype=bool)])
    expected = iter(zip(mesh.node_ids[live_nodes], mesh.node_xyz_m[live_nodes], strict=True))
    output, parameters = [], {}
    for line in lines:
        if not line.startswith("N,"):
            output.append(line)
            continue
        _, node, *coordinates = line.split(",")
        identity, values = next(expected)
        require(int(node)==identity and tuple(map(float,coordinates))==tuple(values),
                "原结构节点命令与签名网格不同")
        arguments = []
        for value in values:
            if value and value not in parameters:
                name = f"WBNC{len(parameters)+1}"
                parameters[value] = name
                output.append(f"{name}={dyadic_expression(value)}")
            arguments.append(parameters[value] if value else "0")
        output.append(f"N,{node},"+",".join(arguments))
    require(next(expected,None) is None, "原结构节点命令不完整")
    return output


def gated_driver(lines, count):
    lines = list(lines)
    for step in range(1,count+1):
        tag = f"{step:03}"
        model = f"/INPUT,hmdl{tag},inp"
        marker = f"*CFOPEN,hpre{tag},flag"
        require(lines.count(model)==lines.count(marker)==1 and lines.index(marker)<lines.index(model),
                "原结构阶段与 PRE 门的顺序不符")
        lines.remove(model)
        start = lines.index(marker)
        lines[start:start] = [model, "ALLSEL,ALL", "CSYS,0", "*GET,WBNCOUNT,NODE,0,COUNT",
            "*DIM,WBNDAT,ARRAY,WBNCOUNT,4", "WBNODE=0", "*DO,WBNIDX,1,WBNCOUNT", "WBNODE=NDNEXT(WBNODE)",
            "WBNDAT(WBNIDX,1)=WBNODE", "WBNDAT(WBNIDX,2)=NX(WBNODE)", "WBNDAT(WBNIDX,3)=NY(WBNODE)",
            "WBNDAT(WBNIDX,4)=NZ(WBNODE)", "*ENDDO", f"*CFOPEN,coords{tag},txt", "*VLEN,WBNCOUNT",
            "*VWRITE,WBNDAT(1,1),WBNDAT(1,2),WBNDAT(1,3),WBNDAT(1,4)", "(4E26.17E3)", "*CFCLOS", "*DEL,WBNDAT"]
    return lines


def verify_pre_coordinates(monitor, mesh, row, path):
    ids = np.unique(mesh.connectivity[np.asarray(row["active"],dtype=bool)])
    raw, fingerprint = read_closed(path, monitor.work)
    table = np.loadtxt(BytesIO(raw),dtype=np.float64,ndmin=2)
    require(table.shape==(len(ids),4) and np.array_equal(table[:,0],mesh.node_ids[ids]),
            "求解前原生节点编号或数量与签名网格不同")
    proof = coordinate_identity.coordinate_proof(mesh.node_xyz_m[ids],table[:,1:])
    pin = monitor.publish(path,"PRE_SOLVE_SIGNED_COORDINATE_EXPORT",fingerprint["sha256"],fingerprint["identity"])
    monitor.lifecycle_event("STRUCTURAL_PRE_SOLVE_COORDINATES_VERIFIED", physical_step=row["physical_step"],
                           structural_stage=row["native_stage"], sha256=pin["sha256"], **proof)
    return {**proof,"export":pin}


def bind_engine(source):
    return coordinate_release.edit(source, (
        ("def run(root, release, grant, evidence):",
         "from ansys_simulation_agent.apdl_workbench_v14.structure_dyadic import verify_pre_coordinates\n\n"
         "def run(root, release, grant, evidence):"),
        ('                        publish_ack(work,i,"PRE",monitor,case_limit=cap)',
         '                        coordinates = verify_pre_coordinates(monitor,mesh,row,work/f"coords{tag}.txt")\n'
         '                        publish_ack(work,i,"PRE",monitor,case_limit=cap)'),
        ('"native":retained,"DPF":dpf}', '"native":retained,"DPF":dpf,"pre_solve_coordinates":coordinates}'),
    ), ENGINE)


def compiled(original):
    mesh, rows, _ = structure.decode_inputs(original)
    folder = original/"structural"
    decks = {f"hmdl{i:03}.inp":nodal_input((folder/f"hmdl{i:03}.inp").read_text("ascii").splitlines(), mesh, row)
             for i,row in enumerate(rows,1)}
    driver = gated_driver((folder/structure.MASTER).read_text("ascii").splitlines(),len(rows))
    structure.audit_commands(driver,list(decks.values()))
    return decks | {structure.MASTER:driver}


def request(root, meta):
    return structure_live.request(root,meta) | {"coordinate_input_policy":POLICY,
        "coordinate_revision_of":meta["coordinate_revision_of"]}


def publish(candidate):
    from .registry import origin

    original, evidence, digest = origin(candidate)
    base = structure_live.verify(original)
    index = evidence/"NATIVE_EVIDENCE_SHA256_INDEX.json"
    verified_sha(index,digest)
    journal = project.load_json(index)
    receipt = evidence/"BATCH_NATIVE_RECEIPT.json"
    verified_sha(receipt,journal["files"][str(receipt)])
    raw = project.load_json(receipt)
    require(raw["status"]=="FAIL_OR_BLOCKED" and raw["MAPDL_launches"]==raw["SOLVE_calls"]==1
            and raw["actual_POST_ACK"]==[],"坐标修订需要原首事件未提交的正式回执")
    stop = evidence/"JOB_EXIT_AFTER_STOP.json"
    stop_pin = verified_sha(stop,journal["files"][str(stop)])
    exit_info = project.load_json(stop)
    require(exit_info["controlled_termination"] and exit_info["job_drained_and_retained_processes_signalled"]
            and exit_info["all_kernel_member_exit_codes_proven"] and exit_info["kernel_active_count"]==0
            and exit_info["inspection_error"] is None and raw["monitor_closed"] and raw["monitor_fault"] is None
            and raw["licenses"]["after"]==raw["licenses"]["before"],"原启动的收尾与许可证归还证据不完整")
    work = Path(raw["work"])
    log = work/"dpf_resident.raw"
    verified_sha(log,journal["files"][str(log)])
    require("RST coordinate exceeds binary64 roundtrip identity" in log.read_text("utf-8"),
            "首事件失败与坐标往返无关")
    base_release = original/"OFFLINE_RELEASE.json"
    parent = {"candidate":str(original),"release_sha256":sha_file(base_release),"index_sha256":digest,
              "native_receipt":str(receipt)}
    stamp = project.identity({"parent":parent,"policy":sha_file(__file__)})[:12].lower()
    root = smp.CANDIDATES/(PREFIX+stamp)
    if not root.exists():
        paths = base["runtime_inputs"] | {str(base_release):parent["release_sha256"],str(receipt):journal["files"][str(receipt)],
                    str(index):digest,str(stop):stop_pin,str(log):journal["files"][str(log)],
                    str(Path(__file__).resolve()):sha_file(__file__)}
        paths.update({path:pin for path,pin in base["files"].items() if Path(path).is_relative_to(original)
                      and (Path(path).suffix==".inp" or Path(path).name in {ENGINE,structure.PLAN,"REFERENCE.npz"})})
        meta = {key:value for key,value in base.items() if key not in {"files","revision_of"}}
        meta |= release.identity(root.name,structure.STATUS,structure.POLICY) | {"runtime_inputs":paths,
                    "coordinate_input_policy":POLICY,"coordinate_revision_of":parent}
        decks = compiled(original)
        graph = project.load_json(original/structure.GRAPH)
        coordinate_bytes = meta["expected_solves"] * graph["nodes"] * 106
        deck_growth = max(0, sum(sum(len(line)+1 for line in commands) - (original/"structural"/name).stat().st_size
                                 for name,commands in decks.items()))
        meta["conditional_working_estimate_bytes"] += coordinate_bytes + deck_growth
        require(meta["conditional_working_estimate_bytes"]<=meta["resources"]["working_bytes"],
                "新增原生节点回读超出原结构工作数据预算")
        with release.staging("structure_dyadic") as stage:
            for folder in ("structural","config"):
                (stage/folder).mkdir()
            for name in STATIC_FILES:
                shutil.copyfile(original/name,stage/name)
            for name,commands in decks.items():
                (stage/"structural"/name).write_bytes(("\n".join(commands)+"\n").encode("ascii"))
            (stage/"batch_entry.py").write_text(ENTRY,encoding="ascii")
            (stage/ENGINE).write_bytes(bind_engine((original/ENGINE).read_text("utf-8")))
            release.commit(stage,root,meta,paths,request=request)
    verify(root)
    return root


def verify(candidate):
    root = project_path(candidate)
    meta = structure.verify(root)
    require(root.name.startswith(PREFIX) and meta["coordinate_input_policy"]==POLICY
            and meta["runtime_inputs"]=={name:pin for name,pin in meta["files"].items()
                                         if not Path(name).is_relative_to(root)},"坐标修订的运行协议发生变化")
    original = project_path(meta["coordinate_revision_of"]["candidate"])
    base = project.load_json(original/"OFFLINE_RELEASE.json")
    require(all(meta["files"][str(root/name)]==base["files"][str(original/name)] for name in STATIC_FILES)
            and all(meta[k]==base[k] for k in ("backend","resources","science_thresholds","closeout_policy","coordinate_policy",
                                              "expected_solves","source_native_index_sha256"))
            and {p.name:p.read_text("ascii").splitlines() for p in (root/"structural").glob("*.inp")}==compiled(original)
            and (root/ENGINE).read_bytes()==bind_engine((original/ENGINE).read_text("utf-8")),
            "坐标修订超出原结构命令、科学输入或批准边界")
    return meta


def entry(path, options=None):
    verify(path)
    return structure.entry(path, options)
