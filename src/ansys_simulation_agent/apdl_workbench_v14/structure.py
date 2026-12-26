"""Publish selected elastic structural events from committed substrate histories."""

import argparse
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase3.replay import atomic_npz
from ansys_simulation_agent.apdl_platform_phase5.mechanics import Mechanics
from ansys_simulation_agent.apdl_platform_phase5.native import TOLERANCE, audit_commands, decode_inputs, driver, render_model
from ansys_simulation_agent.apdl_platform_phase5_followup import coordinate_release, native_suite
from ansys_simulation_agent.apdl_platform_phase6 import native_structure, native_structure_outputs, structural_transfer
from ansys_simulation_agent.apdl_platform_phase6.replay import gauges
from ansys_simulation_agent.apdl_platform_phase6.solid_reference import Hex8Reference
from ansys_simulation_agent.apdl_platform_phase6.subcells import split_hex8
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.surface import save_lines
from ansys_simulation_agent.apdl_workbench import project, results
from ansys_simulation_agent.apdl_workbench_v11 import structure as previous

from . import native_data, release


POLICY = "WORKBENCH_V14_COMMITTED_SUBSTRATE_ELASTIC_HISTORY_V1"
PREFIX = "wb14_structure_"
STATUS = "OFFLINE_PREPARED_WB14_ELASTIC_STRUCTURE_PENDING"
GRAPH,PLAN,MASTER = previous.GRAPH,previous.PLAN,previous.MASTER
ENTRY = previous.ENTRY.replace("apdl_workbench_v11.structure","apdl_workbench_v14.structure")
MESH_KEYS = ("node_ids","node_xyz_m","element_ids","connectivity","material_ids","regions","axes","volume_m3","first_active_step")
THICKNESS_SUBDIVISIONS = (2, 4, 8, 16, 32)


class SelectedMechanics(Mechanics):
    """Advance material references on every increment. Solve only requested outputs and reference events."""

    def __init__(self, mesh, library, schedule, source_identity, selected):
        super().__init__(mesh,library,schedule,source_identity)
        self.selected = selected

    def response(self, state, step, time, role, T, alpha):
        if role=="PHYSICAL_ENDPOINT" and step not in self.selected:
            # Mechanics.advance stores these arrays for checkpoint/output only.
            # _check_parent and later reference solves consume the actual material state.
            a = state.arrays
            return SimpleNamespace(displacement_m=a["displacement_m"],reaction_N=a["reaction_N"],
                kinematic_strain=a["kinematic"],reference_strain=a["reference"],total_strain=a["total"],
                thermal_strain=a["thermal"],chemical_strain=a["chemical"],elastic_strain=a["elastic"],stress_Pa=a["stress_Pa"])
        return super().response(state,step,time,role,T,alpha)


def layout(dataset, steps, z_children):
    require(z_children in THICKNESS_SUBDIVISIONS,"结构厚向子划分可选 2、4、8、16 或 32")
    model = dataset.model
    mode,library,fixed,schedule,decision = previous._case_policy(dataset)
    selected = ({max(1,dataset.count//2),dataset.count} if steps is None else set(steps)|{dataset.count})
    require(all(type(i) is int and 1<=i<=dataset.count for i in selected) and len(selected)<=135,
            "结构输出步超出正式 POST 范围或 137 次总求解保护")
    child_count = len(model.definition.element_ids)*4*z_children
    reference_bytes = child_count*(6200+1900*(len(selected)+2))
    sparse_bytes = 2*child_count*32_768
    estimate = max(reference_bytes*2,sparse_bytes)
    require(estimate<=model.resources["controller_rss_bytes"],
            "结构参考预计超过配置 RSS。请减少输出事件或选择较小的核验区域/模型")
    return SimpleNamespace(mode=mode,library=library,fixed=fixed,schedule=schedule,decision=decision,
        selected=sorted(selected),subdivisions=[2,2,z_children],sparse_bytes=estimate,reference_bytes=reference_bytes)


def compile_events(dataset, target, steps=None, z_children=2):
    """Compile one signed-source plan; callers may pass an explicitly offline test history."""
    model = dataset.model
    contract = layout(dataset,steps,z_children)
    clamped, schedule = contract.fixed,contract.schedule
    runner = SelectedMechanics(model.definition,contract.library,schedule,dataset.identity,set(contract.selected))
    mapping = split_hex8(model.definition,tuple(contract.subdivisions))
    fine_mapping = split_hex8(model.definition,(2,2,2*z_children))
    mesh = mapping.mesh
    solver,finer = Hex8Reference(mesh),Hex8Reference(fine_mapping.mesh)
    target.mkdir(exist_ok=False,parents=True)
    arrays = {key:getattr(mesh,key) for key in MESH_KEYS}
    rows,all_events = [],[]
    published_roles = {"PHYSICAL_ENDPOINT","BEFORE_RELEASE","AFTER_RELEASE"}
    for increment in dataset.increments():
        snapshots = []
        endpoint = runner.advance(increment,event_sink=snapshots.extend)
        candidates = list(snapshots)
        release_here = any(s.role=="AFTER_RELEASE" and s.time_s==increment.right_s for s in candidates)
        if increment.step in contract.selected and not release_here:
            candidates.append(endpoint)
        for state in candidates:
            released = schedule.release_s is not None and (
                state.time_s>schedule.release_s or state.time_s==schedule.release_s
                and state.role not in {"PRE_EVENT","BEFORE_RELEASE"})
            number = len(all_events)+1
            event = {"event_id":f"{number:04}_{state.role}_{state.step:04}","role":state.role,
                "physical_step":state.step,"physical_time_s":str(state.time_s),"joint_sha256":increment.joint_sha256,
                "released":released,"qualification":"HISTORY_REFERENCE_ONLY"}
            all_events.append(event)
            if state.role not in published_roles:
                continue
            if not np.any(state.mechanical_active):
                event["qualification"] = "EMPTY_PRE_GEL_DOMAIN"
                continue
            max_ref = float(np.max(np.abs(state.reference_strain[state.mechanical_active])))
            event["max_abs_reference_strain"] = max_ref
            require(max_ref<=1e-14,
                    f"{event['event_id']} 需要非零出生/凝胶参考构形的独立原生验证，未发布")
            child = structural_transfer.child_state(mapping,state,gauges(mesh) if released else clamped)
            fine_child = structural_transfer.child_state(fine_mapping,state,gauges(fine_mapping.mesh) if released else clamped)
            bbar,eigen = previous._measure(solver,child)
            fine,_ = previous._measure(finer,fine_child)
            live = child.mechanical_active
            measures = structural_transfer.referenced_components(mesh,bbar,live)
            fine_measures = structural_transfer.referenced_components(fine_mapping.mesh,fine,fine_child.mechanical_active)
            gaps = previous._spatial(measures,fine_measures)
            require(all(entry["pass"] for entry in gaps.values()),f"{event['event_id']} 厚度细化科学对照未通过：{gaps}")
            full = solver.solve(live,child.fixed,child.compliance_local,eigen,formulation="FULL")
            n = len(rows)+1
            require(n<=137,"超过原生结构候选 SOLVE 上限")
            event.update(qualification="QUALIFIED_BBAR_SPATIAL_REFERENCE",native_stage=n,spatial_review=gaps,
                         same_mesh_BBAR_measures=measures,refined_BBAR_measures=fine_measures)
            row = {k:event[k] for k in ("event_id","role","physical_step","physical_time_s","joint_sha256","released")}
            rows.append(row | {"native_stage":n,"active":live.tolist(),
                "fixed":{str(k):float(v) for k,v in child.fixed.items()},"comparison":previous.COMPARISON})
            for prefix,field in (("",bbar),("full_",full)):
                arrays.update({f"{prefix}u_{n}":field.displacement_m,f"{prefix}stress_{n}":field.stress_Pa.mean(axis=1),
                    f"{prefix}elastic_{n}":field.elastic_strain.mean(axis=1),f"{prefix}reaction_{n}":field.reaction_N})
            arrays.update({f"stress_gauss_{n}":bbar.stress_Pa,f"elastic_gauss_{n}":bbar.elastic_strain,
                f"thermal_strain_{n}":child.thermal_strain,f"chemical_strain_{n}":child.chemical_strain})
            save_lines(target/f"hmdl{n:03}.inp",render_model(mesh,child))
    require(rows and rows[-1]["physical_step"]==dataset.count,"终态没有满足结构原生前置条件")
    graph = {"mode":contract.mode,"native_thermal_steps":dataset.count,"fixture":clamped,
        "material_library_sha256":contract.library.identity,"source_index_sha256":dataset.identity,
        "original_release_decision":contract.decision,"thermal_release_sha256":dataset.release_sha,
        "thermal_candidate":str(dataset.candidate),"thermal_evidence":str(dataset.evidence),
        "usable_release_exact_s":str(schedule.release_s) if schedule.release_s is not None else None,
        "nodes":len(mesh.node_ids),"elements":len(mesh.element_ids),"reference_rss_estimate_bytes":contract.sparse_bytes,
        "rational_clock":True,"selected_native_events":len(rows),"events":all_events,"launches":0}
    project.write_exclusive(target/GRAPH,graph)
    response = [SimpleNamespace(mechanical_active=np.asarray(r["active"]),fixed={int(k):v for k,v in r["fixed"].items()},
                                role=r["role"]) for r in rows]
    master = driver(mesh,response)+["/EXIT,NOSAVE"]
    audit_commands(master,[(target/f"hmdl{i:03}.inp").read_text("ascii").splitlines() for i in range(1,len(rows)+1)])
    save_lines(target/MASTER,master)
    atomic_npz(target/"REFERENCE.npz",**arrays)
    project.write_exclusive(target/PLAN,{"stages":rows,"study":{k:v for k,v in graph.items() if k!="events"}|
        {"subdivisions":contract.subdivisions,"spatial_reference_subdivisions":[2,2,2*z_children],
         "spatial_limits":native_structure.SPATIAL_LIMITS}})
    return graph


def request(root, meta):
    return native_suite.request(root,meta)|{"coordinate_policy":coordinate_release.POLICY}


def publish(source, *, steps=None, z_children=2):
    require(source.metadata["structure_input_ready"],"结构发布需要完整、可信已提交且安全关闭的原生热史")
    verified_sha(previous.TEMPLATE/"OFFLINE_RELEASE.json",previous.TEMPLATE_SHA)
    kernel = project.load_json(previous.TEMPLATE/"OFFLINE_RELEASE.json")
    names = ("atomic_ack.py",native_structure.ENGINE,coordinate_release.WORKER)
    kit = {n:(previous.TEMPLATE/n).read_bytes() for n in names
           if verified_sha(previous.TEMPLATE/n,kernel["files"][str(previous.TEMPLATE/n)])}
    policy = {str(Path(__file__).resolve()):sha_file(__file__),str(Path(native_data.__file__).resolve()):sha_file(native_data.__file__)}
    fingerprint = project.identity({"source":source.identity,"steps":steps,"z":z_children,"policy":policy})[:12].lower()
    case = PREFIX+fingerprint
    root = smp.CANDIDATES/case
    if root.exists():
        verify(root)
        return root
    with release.staging("structure") as stage:
        graph = compile_events(source,stage/"structural",steps,z_children)
        count = graph["selected_native_events"]
        for name in (GRAPH,PLAN,"REFERENCE.npz"):
            (stage/"structural"/name).rename(stage/name)
        size = sum(path.stat().st_size for path in stage.rglob("*") if path.is_file())
        expected_native = count*(8_388_608 + graph["elements"]*12000 + graph["nodes"]*2000)
        require(size+expected_native <= native_structure.CAPS["working_bytes"],
                "结构事件的原生及独立场文件超过签名工作数据预算")
        for name,data in kit.items():
            (stage/name).write_bytes(data)
        (stage/"config").mkdir()
        (stage/"config/ack_case.toml").write_text(f"[numerical]\nmax_steps = {count}\n",encoding="ascii")
        (stage/"batch_entry.py").write_text(ENTRY,encoding="ascii")
        pins = {p:pin for p,pin in kernel["files"].items() if Path(p).suffix.lower() in {".py",".exe",".dll",".pyd"}
                and not Path(p).is_relative_to(previous.TEMPLATE)}
        pins.update({str(previous.TEMPLATE/n):kernel["files"][str(previous.TEMPLATE/n)] for n in names})
        pins.update(policy)
        pins[str(previous.TEMPLATE/"OFFLINE_RELEASE.json")] = previous.TEMPLATE_SHA
        pins[str(source.candidate/"OFFLINE_RELEASE.json")] = source.release_sha
        pins.update(source.structure_pins())
        meta = release.identity(case,STATUS,POLICY)|{"case":"workbench_v14_elastic_substrate",
            "source_native_index_sha256":source.identity,"source_native_evidence":str(source.evidence),
            "expected_solves":count,"engineering_policy":smp.POLICY,"coordinate_policy":coordinate_release.POLICY,
            "source_acceptance_policy":POLICY,"resources":native_structure.CAPS,"closeout_policy":native_suite.policy(),
            "backend":kernel["backend"],"science_thresholds":TOLERANCE,"master":MASTER,
            "python":str(Path(sys.executable).resolve()),"conditional_working_estimate_bytes":size+expected_native}
        release.commit(stage,root,meta,pins,request=request)
    verify(root)
    return root


def verify(path):
    root = project_path(path)
    meta = release.verify_inventory(root)
    require(root.name.startswith(PREFIX) and meta["status"]==STATUS and meta["process_policy"]==POLICY
            and meta["source_acceptance_policy"]==POLICY and meta["engineering_policy"]==smp.POLICY
            and meta["coordinate_policy"]==coordinate_release.POLICY and meta["resources"]==native_structure.CAPS
            and meta["closeout_policy"]==native_suite.policy() and meta["science_thresholds"]==TOLERANCE,
            "结构候选的科学和工程协议发生变化")
    mesh,rows,_ = decode_inputs(root)
    n = meta["expected_solves"]
    graph = project.load_json(root/GRAPH)
    require(1<=n==len(rows)<=137 and graph["source_index_sha256"]==meta["source_native_index_sha256"]
            and all(r["native_stage"]==k and r["comparison"]==previous.COMPARISON and
                    len(r["active"])==len(mesh.element_ids) and any(r["active"])
                    and (not r["released"] or graph["usable_release_exact_s"]) for k,r in enumerate(rows,1)),
            "已签事件、约束释放或实体身份不一致")
    folder = root/"structural"
    audit_commands((folder/MASTER).read_text("ascii").splitlines(),[(folder/f"hmdl{i:03}.inp").read_text("ascii").splitlines() for i in range(1,n+1)])
    signed = project.load_json(root/"SINGLE_RUN_REQUEST.json")
    require(signed["standalone_approval_json"]==request(root,meta)["standalone_approval_json"],
            "结构批准对象与发布不一致")
    return meta


def entry(path, options=None):
    cli = argparse.ArgumentParser(description=__doc__)
    choice = cli.add_mutually_exclusive_group(required=True)
    choice.add_argument("--plan",action="store_true")
    choice.add_argument("--native-structure",action="store_true")
    for key in ("approval-file","approval-sha256","evidence-root"):
        cli.add_argument("--"+key)
    args = cli.parse_args(options)
    root = project_path(path)
    meta = verify(root)
    if args.plan:
        print(project.encoded(project.load_json(root/"SINGLE_RUN_REQUEST.json")).decode("utf-8"),end="")
        return 0
    smp.configure(root)
    grant = smp.approved_grant(root,meta,args.approval_file,args.approval_sha256)
    require(grant.get("production_closeout_policy")==meta["closeout_policy"]["name"]
            and grant.get("source_acceptance_policy")==POLICY
            and grant.get("coordinate_policy_approval")==coordinate_release.POLICY and args.evidence_root,
            "结构运行需要对应的作者单次批准和最终工程策略")
    spec = importlib.util.spec_from_file_location("signed_wb14_structure",root/native_structure.ENGINE)
    code = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(code)
    with smp.launch_lock():
        report = code.run(root,meta,grant,smp.Evidence(project_path(args.evidence_root)))
    print(project.encoded(report).decode("utf-8"),end="")
    return 0 if report["status"]=="NATIVE_STRUCTURE_AND_CLOSEOUT_VERIFIED" else 2


class Dataset:
    """Read original structural exports lazily and reuse the Phase 6 field definitions."""

    structural = True

    def __init__(self, candidate, evidence, index):
        self.release = verify(candidate)
        (self.candidate,self.evidence,self.identity,self.release_sha,
         self.pins,self.receipt,self.work) = native_data.authenticated_run(candidate,evidence,index,structural=True)
        self.key = self.release["case_id"]
        self.mesh,self.rows,self.reference = decode_inputs(self.candidate)
        self.count = len(self.rows)
        self.pin = self.identity
        expected = list(range(1,self.count+1))
        raw = self.receipt
        require(raw["actual_POST_ACK"]==raw["stages_POST_committed"]==expected and raw["SOLVE_calls"]==self.count
                and raw["science"]=="NATIVE_STRUCTURE_AND_INDEPENDENT_RST_VERIFIED","结构结果缺少正式事件提交")
        self.metadata = {"frames":self.count,"science":raw["science"],"engineering":raw["status"],"source_sha256":self.identity}

    def frame(self,index):
        require(0<=index<self.count,"结构事件超出正式结果范围")
        row = self.rows[index]
        n = index+1
        where = self.work/f"structural_stage{n:03}.json"
        import json
        doc = json.loads(native_data.read(where,self.pins))
        require(all(doc[k]==v for k,v in row.items()) and doc["DPF"]["header"]["PrecKey"]==0
                and "same_mesh_BBAR_gauss_max_abs" in doc["DPF"]["readback"],"结构事件或独立回读身份不同")
        for ext in ("db","rst"):
            path = self.work/f"hist{n:03}.{ext}"
            require(self.pins[str(path)]==doc["native"][ext]["sha256"],"原生结构文件身份不同")
        field = self.work/f"hs{n:03}.txt"
        require(self.pins[str(field)]==doc["export"]["sha256"],"结构输出不是正式 POST 文件")
        data,errors = native_structure.compare_stage(native_data.read(field,self.pins),self.mesh,row,self.reference,n)
        require(doc["errors"]==errors,"原生结构独立参考不同")
        metrics,_,warp = native_structure_outputs.stage_metrics(self.mesh,data,row,doc,self.reference)
        thermal = self.reference[f"thermal_strain_{n}"][:,0]
        chemical = self.reference[f"chemical_strain_{n}"][:,0]
        legacy = object.__new__(results.Phase6Dataset)
        legacy.key,legacy.structural,legacy.count,legacy.pin = self.key,True,1,self.pins[str(where)]
        legacy.xyz,legacy.cells = self.mesh.node_xyz_m,self.mesh.connectivity
        legacy.series = [metrics]
        legacy.data = {name:np.asarray([value]) for name,value in {
            "exact_time_s":row["physical_time_s"],"event_id":row["event_id"],"thermal_joint_sha256":row["joint_sha256"],
            "mechanically_active":row["active"],"displacement_m":data.u,"reaction_N":data.reactions,
            "top_detrended_z_m":warp,"stress_global_Pa":data.stress,"elastic_strain_global":data.elastic,
            "thermal_strain_global":thermal,"chemical_strain_global":chemical,
            "total_strain_since_gel_global":data.elastic+(thermal+chemical)}.items()}
        legacy.data |= {"node_id":self.mesh.node_ids,"element_id":self.mesh.element_ids,
                        "material_id":self.mesh.material_ids,"material_axes":self.mesh.axes}
        frame = legacy.frame(0)
        frame.index = index
        return frame
