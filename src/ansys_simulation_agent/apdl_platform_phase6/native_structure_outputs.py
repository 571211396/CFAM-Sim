"""Export the indexed, committed ANSYS structure history and its provenance."""

from collections import Counter
from contextlib import closing
import csv
from fractions import Fraction
import os
from pathlib import Path
import re
import shutil

import numpy as np

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_bpr_r2.reader import protected_input
from ansys_simulation_agent.apdl_platform.paths import project_path
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_platform_phase3.replay import HEX8, atomic_npz
from ansys_simulation_agent.apdl_platform_phase5.native import decode_inputs
from ansys_simulation_agent.apdl_platform_phase5.post import warpage
from ansys_simulation_agent.apdl_platform_smp import runner as smp
from ansys_simulation_agent.apdl_platform_smp.evidence import read_closed, read_json, write_json

from . import native_structure, native_structure_r2


STRUCTURAL_FILE = re.compile(r"hist\d{3}\.(?:rst|db)|hs\d{3}\.txt|structural_stage\d{3}\.json|"
                             r"[gh](?:pre|post)\d{3}\.(?:flag|ok)|batch_done\.flag")


def preserve_files(work, evidence, index, pins, destination, extras):
    """Copy only indexed native files and the original approval and start claim."""
    from windows_path_guard import RootLease

    captured = {}
    folders = [(work, "native"), (evidence, "formal")]
    logs = evidence / "raw_logs"
    folders.append((logs, "raw_logs") if logs.is_dir() else (work, "raw_logs"))
    for folder, section in folders:
        with closing(RootLease(folder)) as lease:
            for path_, pin in pins.items():
                path = Path(path_)
                if path.parent != folder:
                    continue
                if section == "native" and not STRUCTURAL_FILE.fullmatch(path.name):
                    continue
                if section == "raw_logs" and path.suffix not in {".out", ".err", ".raw", ".log", ".mntr"}:
                    continue
                target = destination / section / path.name
                target.parent.mkdir(exist_ok=True, parents=True)
                if lease.check(path).size == 0:
                    raw, proof = read_closed(path, folder)
                    require(raw == b"" and proof["sha256"] == pin, "Empty native log changed")
                    with target.open("xb") as output:
                        output.write(raw)
                else:
                    with protected_input(lease, path, 512 * 1024**2):
                        with path.open("rb") as source, target.open("xb") as output:
                            shutil.copyfileobj(source, output, 1024**2)
                verified_sha(target, pin)
                captured[target.relative_to(destination).as_posix()] = {"original":str(path),"sha256":pin}
    for path, pin in ((index, sha_file(index)), *extras):
        target = destination / "formal" / path.name
        verified_sha(path, pin)
        with path.open("rb") as source, target.open("xb") as output:
            shutil.copyfileobj(source, output, 1024**2)
        verified_sha(target, pin)
        captured[target.relative_to(destination).as_posix()] = {"original":str(path),"sha256":pin}
    return captured


def top_profile(mesh, displacement, live):
    xyz = mesh.node_xyz_m
    ids = np.unique(mesh.connectivity[live])
    top = ids[xyz[ids,2] == xyz[ids,2].max()]
    fit = warpage(xyz[top], displacement[top])
    edge = ids[(xyz[ids,2] == xyz[:,2].max()) & (xyz[ids,1] == xyz[:,1].min())]
    curvature = None
    if len(edge) >= 3:
        x = xyz[edge,0]
        span = float(np.ptp(x))
        if span > 0:
            c = np.polynomial.polynomial.polyfit((x-x.min())/span, displacement[edge,2],2)
            curvature = float(-2*c[2]/span**2)
    return top, fit, curvature


def stage_metrics(mesh, fields, row, native_proof, reference):
    live = np.asarray(row["active"])
    present = np.unique(mesh.connectivity[live])
    k = row["native_stage"]
    stress = fields.stress[live]
    w = mesh.volume_m3[live]
    a,b,c = mesh.axes[live,:,0].T
    # The RST/APDL global components use XX, YY, ZZ, XY, YZ, XZ.
    fibre = np.einsum("ec,ec->e", stress, np.c_[a*a,b*b,c*c,2*a*b,2*b*c,2*a*c])
    top, fit, curvature = top_profile(mesh, fields.u, live)
    bbar_top = top_profile(mesh, reference[f"u_{k}"], live)
    full_top = top_profile(mesh, reference[f"full_u_{k}"], live)
    def peak(u):
        return float(np.linalg.norm(u[present], axis=1).max())
    result = {"native_stage":k,"event_id":row["event_id"],"role":row["role"],"released":row["released"],
              "physical_step":row["physical_step"],"physical_time_s":row["physical_time_s"],
              "thermal_joint_sha256":row["joint_sha256"],"active_nodes":len(present),"active_elements":int(live.sum()),
              "fixed_dofs":len(row["fixed"]),"max_displacement_m":peak(fields.u),"curvature_edge_per_m":curvature,
              "peak_abs_Sxx_Pa":float(np.abs(stress[:,0]).max()),
              "peak_abs_fibre_stress_Pa":float(np.abs(fibre).max()),
              "mean_abs_Sxx_Pa":float(np.dot(w, np.abs(stress[:,0]))/w.sum()),
              "peak_abs_elastic_strain":float(np.abs(fields.elastic[live]).max()),
              "max_support_reaction_N":float(np.abs(fields.reactions).max()),
              "resultant_force_N":fields.reactions.sum(axis=0).tolist(),
              "resultant_moment_Nm":np.cross(mesh.node_xyz_m,fields.reactions).sum(axis=0).tolist(),
              "top_warpage_peak_to_peak_m":None if fit is None else fit["detrended_z_peak_to_peak_m"],
              "curvature_top_xx_xy_yy_per_m":None if fit is None else fit["small_slope_curvature_xx_xy_yy_1_m"],
              "independent_BBAR_peak_displacement_m":peak(reference[f"u_{k}"]),
              "independent_FULL_peak_displacement_m":peak(reference[f"full_u_{k}"]),
              "independent_BBAR_top_warpage_m":None if bbar_top[1] is None else bbar_top[1]["detrended_z_peak_to_peak_m"],
              "independent_FULL_top_warpage_m":None if full_top[1] is None else full_top[1]["detrended_z_peak_to_peak_m"],
              "independent_BBAR_edge_curvature_per_m":bbar_top[2],
              "independent_FULL_edge_curvature_per_m":full_top[2],
              "native_result_set":native_proof["native_result_set"] if "native_result_set" in native_proof else
                {"load_step":1,"substep":1,"local_static_clock":1,"result_set_count":1},
              "scientific_errors":native_proof["errors"],"independent_RST":native_proof["DPF"]}
    fibre_field = np.full(len(live), np.nan)
    fibre_field[live] = fibre
    out_of_plane = np.full(len(mesh.node_ids), np.nan)
    if fit is not None:
        out_of_plane[top] = fit["detrended_z_m"]
    return result, fibre_field, out_of_plane


def review_warnings(archive, stages):
    counts = Counter()
    details=[]
    native_stage=None
    active_lines=None
    with (archive/"raw_logs/batch2a.out").open("rb") as stream:
        for line_number, raw in enumerate(stream,1):
            line=raw.strip()
            if line.startswith(b"REAL_HISTORY_SOLVE_") and len(line)==22:
                native_stage=int(line[-3:])
            if raw.lstrip().startswith(b"*** WARNING ***"):
                active_lines=[]
                details.append({"raw_line":line_number,"native_stage":native_stage,"lines":active_lines})
            elif active_lines is not None:
                if line and not line.startswith(b"***") and len(active_lines)<6:
                    active_lines.append(line.decode("utf-8",errors="backslashreplace"))
                else:
                    active_lines=None
    for finding in details:
        stage_no=finding["native_stage"]
        stage=stages[stage_no-1] if stage_no and 1<=stage_no<=len(stages) else None
        content=" ".join(finding.pop("lines"))
        if (stage and stage["fixed_dofs"]==3*stage["active_nodes"] and
                content.startswith("There are no active degrees of freedom.")):
            category="ALL_ACTIVE_DISPLACEMENTS_PRESCRIBED"
        elif (stage and stage["released"] and "calculated reference FORCE" in content and
              stage["max_support_reaction_N"]<=native_structure.TOLERANCE["reaction_resultant_N"]):
            category="LOW_FORCE_REFERENCE_WITH_RELEASED_EQUILIBRIUM_PROVEN"
        else:
            category="REVIEW_RAW_CONTEXT"
        finding.update(category=category,message=content)
        counts[category]+=1
    error_records=(archive/"raw_logs/batch2a.err").read_bytes().count(b"*** WARNING ***")
    return {"main_output_record_counts":dict(counts),"error_log_record_count":error_records,"raw_reviews":details}


def export_structure(root, evidence, index_sha256, destination, *, plots=True):
    root, evidence, out = map(project_path, (root, evidence, destination))
    smp.configure(root)
    release = native_structure_r2.verify(root)
    require(evidence.parent == smp.RUNS, "Use an official signed structural run evidence directory")
    index = evidence / "NATIVE_EVIDENCE_SHA256_INDEX.json"
    verified_sha(index, index_sha256)
    binding = read_json(index)
    pins = binding["files"]
    receipt = evidence / "BATCH_NATIVE_RECEIPT.json"
    verified_sha(receipt, pins[str(receipt)])
    run = read_json(receipt)
    expected = list(range(1, release["expected_solves"]+1))
    claim = Path(run["claim"]["path"])
    work = Path(run["work"])
    require(run["status"] == binding["status"] and run["MAPDL_launches"] == 1 and run["data_integrity"]
            and run["actual_POST_ACK"] == run["stages_POST_committed"] == expected
            and run["SOLVE_calls"] == len(expected) and run["science"] == "NATIVE_STRUCTURE_AND_INDEPENDENT_RST_VERIFIED"
            and claim.parent == smp.CLAIMS and work.parent == storage.storage_paths().mapdl_run_root.resolve(),
            "Full postprocessing requires the original 92 formally committed structural events")
    verified_sha(claim, run["claim"]["sha256"])
    authorization = read_json(claim)
    require(authorization == run["claim"]["binding"] and authorization["evidence_root"] == str(evidence)
            and authorization["work"] == str(work) and authorization["scope"] == release["scope"]
            and authorization["state"] == "START_OCCUPIED_NON_RELEASABLE", "Mismatched consumed authorization")
    verified_sha(root/"batch_entry.py",authorization["entry_sha256"])
    verified_sha(root/"OFFLINE_RELEASE.json",authorization["release_sha256"])
    human = Path(authorization["human_approval_record"])
    verified_sha(human,authorization["human_approval_record_sha256"])
    grant = human.with_name("FORMAL_GRANT.json")
    require(all(authorization[key] == value for key,value in smp.approved_grant(root,release,str(grant),sha_file(grant)).items()),
            "The author message is not bound to these native results")
    before = evidence/"JOINT_PRELAUNCH_INTEGRITY.json"
    after = evidence/"JOINT_POSTRUN_INTEGRITY.json"
    verified_sha(before,pins[str(before)])
    verified_sha(after,pins[str(after)])
    history = read_json(before)["files"]
    require(history == read_json(after)["files"], "Historical file integrity differs")

    mesh, rows, ref = decode_inputs(root)
    z = read_json(root/"STRUCTURAL_PROBE_PLAN.json")["study"]["subdivisions"][2]
    mapped, = (Path(x) for x in release["files"] if Path(x).name == "STRUCTURAL_REFERENCE.npz" and
               Path(x).parent.name == f"z{z:02d}")
    verified_sha(mapped, release["files"][str(mapped)])
    out.mkdir(exist_ok=False, parents=True)
    manifest = preserve_files(work,evidence,index,pins,out,
                              [(claim,run["claim"]["sha256"]),(human,sha_file(human)),(grant,sha_file(grant))])
    states=[]
    arrays={name:[] for name in ("mechanically_active", "displacement_m", "stress_global_Pa", "elastic_strain_global",
                                "reaction_N", "fibre_stress_Pa", "top_detrended_z_m", "thermal_strain_global",
                                "chemical_strain_global", "total_strain_since_gel_global")}
    with np.load(mapped,allow_pickle=False) as transferred:
        for k,row in enumerate(rows,1):
            tag=f"{k:03}"
            frame=read_json(out/"native"/f"structural_stage{tag}.json")
            live=np.asarray(row["active"])
            require(all(frame[key]==value for key,value in row.items()), "Original stage identity differs from the signed plan")
            for suffix in ("rst", "db"):
                name=f"hist{tag}.{suffix}"
                require(frame["native"][suffix]["sha256"] == manifest[f"native/{name}"]["sha256"],"Checkpoint digest mismatch")
            source=out/"native"/f"hs{tag}.txt"
            require(frame["export"]["sha256"] == sha_file(source),"Native structural export differs from its POST digest")
            fields, gaps=native_structure.compare_stage(source.read_bytes(),mesh,row,ref,k)
            require(frame["errors"]==gaps,"Read-back stage differs from the frozen scientific comparison")
            header=frame["DPF"]["header"]
            require(header["PrecKey"]==0 and header["nnod"]==len(np.unique(mesh.connectivity[live]))
                    and header["nelm"]==int(live.sum()) and header["nsets"]==1,"RST result-set or precision mismatch")
            metrics,fibre,warp=stage_metrics(mesh,fields,row,frame,ref)
            states.append(metrics)
            thermal=transferred[f"thermal_strain_{k}"][:,0].copy()
            chemical=transferred[f"chemical_strain_{k}"][:,0].copy()
            thermal[~live]=chemical[~live]=np.nan
            require(np.isfinite(thermal[live]).all() and np.isfinite(chemical[live]).all(),"Missing transferred strain state")
            for name,value in zip(arrays,(live,fields.u,fields.stress,fields.elastic,fields.reactions,fibre,warp,
                                         thermal,chemical,fields.elastic+(thermal+chemical)),strict=True):
                arrays[name].append(value)

    data={key:np.stack(value) for key,value in arrays.items()}
    fields_pin=atomic_npz(out/"NATIVE_STRUCTURAL_FIELDS.npz", **data,
                         exact_time_s=np.asarray([r["physical_time_s"] for r in states]),
                         event_id=np.asarray([r["event_id"] for r in states]),
                         thermal_joint_sha256=np.asarray([r["thermal_joint_sha256"] for r in states]),
                         node_id=mesh.node_ids, coordinates_m=mesh.node_xyz_m,
                         element_id=mesh.element_ids, connectivity_1_based=mesh.node_ids[mesh.connectivity],
                         material_id=mesh.material_ids, material_axes=mesh.axes,
                         component_order=np.asarray(["XX","YY","ZZ","XY","YZ","XZ"]))
    columns=["native_stage","event_id","role","physical_step","physical_time_s","active_elements",
             "max_displacement_m","peak_abs_Sxx_Pa","mean_abs_Sxx_Pa","peak_abs_fibre_stress_Pa",
             "peak_abs_elastic_strain","max_support_reaction_N","curvature_edge_per_m","top_warpage_peak_to_peak_m",
             "independent_BBAR_peak_displacement_m","independent_FULL_peak_displacement_m",
             "independent_BBAR_top_warpage_m","independent_FULL_top_warpage_m"]
    with (out/"STRUCTURAL_HISTORIES.csv").open("x",encoding="utf-8",newline="") as output:
        writer=csv.DictWriter(output,fieldnames=columns,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(states)
    visual = draw_fields(out,mesh,states,data) if plots else []
    record={"source_structural_index_sha256":index_sha256,"source_thermal_index_sha256":release["source_native_index_sha256"],
            "native_receipt_status":run["status"],"native_science":run["science"],"original_logs":run["logs"],
            "native_solve_count":run["SOLVE_calls"],"formal_POST_count":len(expected),"DPF_RST_count":len(states),
            "safe_drain":run["safe_drain"],"license":run["licenses"],"history_identical_files":len(history),
            "peak_controlled_bytes":run["peak_controlled_bytes"],"derived_field_array_sha256":fields_pin,
            "CSV_SHA256":sha_file(out/"STRUCTURAL_HISTORIES.csv"),"figures":{name:sha_file(out/name) for name in visual},
            "source_notes":{"stress_and_elastic_strain":"Native APDL element means with independent RST Gauss proof per event.",
                            "displacement_and_reaction":"ANSYS nodal results; inactive displacements are NaN.",
                            "thermal_and_chemical_strain":"Prescribed uniform subcell components transferred from committed thermal history.",
                            "total_strain":"Native elastic plus prescribed thermal and chemical components, relative to the clamped gel reference.",
                            "warpage":"Derived from native vertical displacement after least-squares removal of top surface plane."},
            "log_review":review_warnings(out, states),"steps":states,"archived_files":manifest}
    write_json(out/"NATIVE_STRUCTURAL_R2_ARCHIVE.json",record)
    return record


def draw_fields(out, mesh, stages, data):
    os.environ["MPLCONFIGDIR"]=str(storage.storage_paths().cache_root)
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    rates=[float(Fraction(row["physical_time_s"])) for row in stages]
    fig, axes=plt.subplots(2,2,figsize=(10.4,6.3),layout="constrained",sharex=True)
    for ax,key,scale,label in zip(axes.ravel(), ("max_displacement_m","peak_abs_Sxx_Pa","max_support_reaction_N",
            "top_warpage_peak_to_peak_m"),(1e6,1e-6,1.,1e6),("Maximum displacement (µm)","Peak mean |Sxx| (MPa)",
            "Maximum support reaction (N)","Top warpage, peak to peak (µm)"),strict=True):
        series=[np.nan if row[key] is None else row[key]*scale for row in stages]
        ax.plot(rates,series,c="#116382",lw=1.8,label="ANSYS")
        if key=="max_displacement_m":
            ax.plot(rates,[row["independent_BBAR_peak_displacement_m"]*scale for row in stages],
                    c="#bd5541",lw=1.1,ls="--",label="Independent B̄")
            ax.legend(frameon=False,fontsize=8)
        ax.axvline(12,c="#625f69",ls=":",lw=1.)
        ax.set_ylabel(label)
        ax.grid(alpha=.16)
    for ax in axes[-1]:
        ax.set_xlabel("Physical time (s)")
    fig.suptitle("Native structure history · release at 12 s")
    history="NATIVE_STRUCTURE_HISTORY.png"
    fig.savefig(out/history,dpi=200,facecolor="white")
    plt.close(fig)

    indices=[i for i,m in enumerate(stages) if m["role"] in {"BEFORE_RELEASE","AFTER_RELEASE"}] + [len(stages)-1]
    fig, axes=plt.subplots(2, len(indices), figsize=(11,6.5),layout="constrained",squeeze=False)
    xyz=mesh.node_xyz_m*1e3
    xylims=((xyz[:,0].min(),xyz[:,0].max()),(xyz[:,1].min(),xyz[:,1].max()))
    scale=float(np.nanmax(np.abs(data["top_detrended_z_m"][indices])))*1e6
    fibre_scale=float(np.nanmax(np.abs(data["fibre_stress_Pa"][indices])))*1e-6
    centres=xyz[mesh.connectivity].mean(axis=1)
    for col,i in enumerate(indices):
        top=np.isfinite(data["top_detrended_z_m"][i])
        active=data["mechanically_active"][i]
        choose=active & (centres[:,2]==centres[active,2].max())
        maps=((xyz[top],data["top_detrended_z_m"][i,top]*1e6,scale),
              (centres[choose],data["fibre_stress_Pa"][i,choose]*1e-6,fibre_scale))
        for line,(pts,values,lim) in enumerate(maps):
            ax=axes[line,col]
            plotted=ax.scatter(pts[:,0],pts[:,1],c=values,cmap="RdBu_r",s=18,marker="s",
                               norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim))
            ax.set(xlim=xylims[0],ylim=xylims[1],aspect="equal",xlabel="X (mm)")
            if col==0:
                ax.set_ylabel("Y (mm)")
            if col==len(indices)-1:
                fig.colorbar(plotted,ax=axes[line,:].tolist(),shrink=.74,
                             label=("Top detrended displacement (µm)" if line==0 else "Top-cell fibre stress (MPa)"))
        role=stages[i]["role"].replace("_"," ").title() if i!=len(stages)-1 else "Cooled"
        axes[0,col].set_title(f"{float(Fraction(stages[i]['physical_time_s'])):g} s · {role}")
    fig.suptitle("Native laminate release and cooled state")
    release="NATIVE_RELEASE_AND_WARPAGE.png"
    fig.savefig(out/release,dpi=220,facecolor="white")
    plt.close(fig)
    return [history,release,draw_cooled_fields(out,mesh,stages[-1],data)]


def draw_cooled_fields(out, mesh, stage, data):
    from matplotlib import pyplot as plt
    from matplotlib.colors import Normalize, TwoSlopeNorm
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    faces={}
    face_counts=Counter()
    live=data["mechanically_active"][-1]
    for e in np.flatnonzero(live):
        for axis in range(3):
            plane=[j for j in range(3) if j!=axis]
            for sign in (-1,1):
                ids=np.flatnonzero(HEX8[:,axis]==sign)
                x,y=HEX8[ids][:,plane].T
                local=ids[np.argsort(np.arctan2(y,x))]
                nodes=mesh.connectivity[e,local]
                key=tuple(sorted(nodes))
                faces[key]=(e,nodes)
                face_counts[key]+=1
    skin=[face for key,face in faces.items() if face_counts[key]==1]
    owner=np.array([e for e,_ in skin])
    nodes=np.stack([conn for _,conn in skin])
    gain=20
    u=data["displacement_m"][-1]
    moved=(mesh.node_xyz_m[nodes]+gain*u[nodes])*1e3
    lo,hi=moved.min(axis=(0,1)),moved.max(axis=(0,1))
    fig=plt.figure(figsize=(13.4,4.65),layout="constrained")
    fields=((np.linalg.norm(u[nodes],axis=2).mean(axis=1)*1e6,"Displacement (µm)","viridis",False),
            (data["fibre_stress_Pa"][-1,owner]*1e-6,"Cell-mean fibre stress (MPa)","RdBu_r",True),
            (data["elastic_strain_global"][-1,owner,0]*1e6,"Cell-mean elastic εxx (µstrain)","PuOr_r",True))
    for i,(values,label,cmap,diverging) in enumerate(fields,1):
        ax=fig.add_subplot(1,3,i,projection="3d")
        limit=float(np.abs(values).max())
        norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit) if diverging else Normalize(0,limit)
        palette=plt.get_cmap(cmap)
        surface=Poly3DCollection(moved,facecolors=palette(norm(values)),edgecolors="#354251",linewidths=.22)
        ax.add_collection3d(surface)
        ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),zlim=(lo[2],hi[2]))
        ax.set_box_aspect(hi-lo)
        ax.set_axis_off()
        fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=ax,orientation="horizontal",
                     shrink=.79,pad=.02,label=label)
    t=float(Fraction(stage["physical_time_s"]))
    fig.suptitle(f"ANSYS cooled structure at {t:g} s · geometry displacement shown at {gain}×")
    name="NATIVE_COOLED_3D.png"
    fig.savefig(out/name,dpi=210,facecolor="white")
    plt.close(fig)
    return name
