"""Portable APDL postprocessing bundles and guarded local graphical sessions."""

from contextlib import contextmanager
import csv
from dataclasses import asdict
from fractions import Fraction
from hashlib import sha256
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from zipfile import ZipFile

import numpy as np

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file, verified_sha
from ansys_simulation_agent.apdl_workbench import project, results
from ansys_simulation_agent.materials.interpolation import evaluate_property

from . import apdl_post_macros as apdl, native_results
from .apdl_post_sources import Sequence


SCHEMA = "APDL_WORKBENCH_POST_PACKAGE_V1"
MANIFEST = "APDL_POST_PACKAGE.json"
APP = "ANSYS251.exe"


@contextmanager
def sequence(*,archive=None,candidate=None,evidence=None,index=None):
    require(bool(archive) != bool(candidate),"Choose an archive or a signed native run")
    require(archive or (evidence and index),"Choose the native run's evidence directory and index SHA")
    data = results.open_dataset(archive) if archive else native_results.open_native(candidate,evidence,index)
    try:
        yield Sequence(data,candidate=candidate,evidence=evidence)
    finally:
        close = getattr(data,"close",None)
        if close is not None:
            close()


@contextmanager
def file_stream(source):
    if source.member is None:
        with source.path.open("rb") as stream:
            yield stream
    else:
        with ZipFile(source.path) as archive, archive.open(source.member) as stream:
            yield stream


def copy_native(source,dest):
    digest = sha256()
    with file_stream(source) as stream, dest.open("xb") as out:
        while chunk := stream.read(4*1024**2):
            digest.update(chunk)
            out.write(chunk)
    require(digest.hexdigest().upper() == source.sha256 and sha_file(dest)==source.sha256,
            f"Native snapshot digest differs: {source.member or source.path}")
    return {"sha256":source.sha256,"bytes":dest.stat().st_size,"source_container":str(source.path),"source_member":source.member}


def target_path(path):
    dest = Path(path).resolve()
    require(dest.drive.upper() == __import__("ansys_simulation_agent.portable",fromlist=["DRIVE"]).DRIVE and dest != Path(__import__("ansys_simulation_agent.portable",fromlist=["ROOT"]).ROOT.anchor),"Choose a separate export folder on the workspace volume")
    require(not dest.exists(),"The APDL destination must be a new separate folder")
    loc = storage.storage_paths()
    require(not dest.is_relative_to(loc.mapdl_run_root) and not dest.is_relative_to(loc.mapdl_temp_root)
            and not dest.is_relative_to(loc.permanent_results_root) and not dest.is_relative_to(storage.PACKAGE_ROOT/"results") and
            not dest.is_relative_to(loc.project_root/"reference"),"Choose an export location outside the frozen result and run registries")
    return dest


def valid_frame(frame):
    n,e = frame.node_ids,frame.element_ids
    require(n.ndim==e.ndim==1 and n.dtype.kind in "iu" and e.dtype.kind in "iu"
            and np.all(n>0) and np.all(e>0) and len(np.unique(n))==len(n) and len(np.unique(e))==len(e),
            "Invalid or ambiguous archived APDL entity IDs")
    require(frame.cells.shape==(len(e),8) and len(frame.xyz_m)==len(n) and np.isfinite(frame.xyz_m).all()
            and np.all((frame.cells>=0)&(frame.cells<len(n))) and frame.active.shape==e.shape,
            "A complete structured HEX8 frame is required")


def heat_field(key, frame, data):
    """Fourier display values from saved nodal T, stored at the original Gauss8 identities."""
    from ansys_simulation_agent.apdl_platform_phase3.replay import GAUSS8, HEX8, shape_weights

    temperature = frame.fields["temperature"].data
    conn = frame.cells[frame.active]
    basis = 1+GAUSS8[:,None,:]*HEX8[None,:,:]
    natural = np.stack([HEX8[:,i]*np.delete(basis,i,axis=-1).prod(axis=-1)/8 for i in range(3)],axis=-1)
    xyz = frame.xyz_m[conn]
    jac = np.einsum("eid,qik->eqdk",xyz-xyz[:,:1],natural)
    require(np.all(np.linalg.det(jac)>0),"Invalid Jacobian in temperature reconstruction")
    grad = np.einsum("qij,eqjd->eqid",natural,np.linalg.inv(jac))
    values = temperature[conn]
    grad_t = np.einsum("eqid,ei->eqd",grad,values-values[:,:1])
    if key == "derived_grad":
        vector = grad_t
        unit, label = "K/m","derived thermal gradient magnitude"
    else:
        if isinstance(data,results.BprDataset):
            t_gp = np.einsum("qi,ei->eq",shape_weights(GAUSS8),values)
            card = data.reader.model.card
            k = np.stack([evaluate_property(p,t_gp) for p in (card.kx,card.ky,card.kz)],axis=-1)
        else:
            props = (data.conductivity if isinstance(data,results.Phase6Dataset) else
                     {mid:card.conductivity_W_mK for mid,card in data.model.thermal.items()})
            k = np.array([props[int(i)] for i in frame.materials[frame.active]])[:,None,:]
        axes = frame.axes[frame.active]
        vector = -np.einsum("edi,eqi->eqd",axes,k*np.einsum("edi,eqd->eqi",axes,grad_t))
        unit,label = "W/m²","derived conductive heat flux magnitude"
    blob = np.full((len(frame.cells),8),np.nan)
    blob[frame.active] = np.linalg.norm(vector,axis=-1)
    return results.Field(blob,"gauss8",unit,label,origin="DERIVED_FROM_ARCHIVED_HEX8_NODAL_T")


def frame_fields(seq, frame, desired):
    fields = dict(frame.fields)
    if desired in {"derived_grad","derived_flux"}:
        require("temperature" in fields,"The selected archive contains no thermal degrees of freedom")
        components = [fields.get(name) for name in ("qx","qy","qz")]
        if desired == "derived_flux" and all(f is not None and f.location=="gauss8" and f.unit=="W/m²"
                                             for f in components):
            vector = np.stack([f.data for f in components],axis=-1)
            fields[desired] = results.Field(np.linalg.norm(vector,axis=-1),"gauss8","W/m²",
                                             "archived conductive heat flux magnitude",
                                             origin="DERIVED_FROM_ARCHIVED_GAUSS8_HEAT_FLUX")
        else:
            fields[desired] = heat_field(desired,frame,seq.dataset)
    return fields


def field_label(key,field):
    names = {"temperature":"nodal temperature","alpha":"degree of cure","alpha_rate":"cure rate",
             "reaction_energy":"reaction energy","hgen":"applied HGEN","birth":"first active increment"}
    return names.get(key,key),field.unit.replace("²","^2").replace("³","^3")


def field_origin(key,field):
    if key in {"alpha","alpha_rate","reaction_energy"}:
        return "COMMITTED_EXTERNAL_GAUSS8_CHEMISTRY"
    if key == "hgen":
        return "ARCHIVED_APPLIED_VOLUMETRIC_HEAT_LOAD"
    if key.startswith("chemical_"):
        return "ARCHIVED_CONSTITUTIVE_CURE_SHRINKAGE"
    return field.origin


def reduce_external(frame,field,key,mask):
    if field.location == "node":
        values = np.mean(field.data[frame.cells[mask]],axis=1)
        reduction = "HEX8 center shape weights (1/8 at each corner)"
    elif field.location == "gauss8":
        data = field.data[mask]
        have = np.isfinite(data)
        valid = np.all(have,axis=1)
        require(not np.any(have.any(axis=1)&~valid),"A live element has partially missing Gauss8 state")
        if key == "reaction_energy":
            vals = np.sum(data[valid],axis=1)
            reduction = "sum of eight archived integration-point energies"
        else:
            from ansys_simulation_agent.apdl_platform_phase3.replay import GAUSS8, HEX8

            xyz = frame.xyz_m[frame.cells[mask][valid]]
            basis = 1+GAUSS8[:,None,:]*HEX8[None,:,:]
            derivative = np.stack([HEX8[:,i]*np.delete(basis,i,axis=-1).prod(axis=-1)/8 for i in range(3)],axis=-1)
            jac = np.linalg.det(np.einsum("eid,qik->eqdk",xyz-xyz[:,:1],derivative))
            require(np.all(jac>0),"Invalid displayed HEX8 volume weights")
            vals = np.divide(np.sum(jac*data[valid],axis=1),np.sum(jac,axis=1))
            reduction = "volume-weighted mean of eight archived Gauss points"
        values = np.full(len(data),np.nan)
        values[valid] = vals
    else:
        require(field.location=="element","Unsupported archived field location")
        values = field.data[mask]
        reduction = "archived per-element scalar"
    present = np.isfinite(values)
    require(present.any(),"The selected material has no finite values for this quantity")
    return frame.element_ids[mask][present],values[present],reduction


def sample_values(frame,structural):
    active_n,live = frame.selection()
    keys = ("Ux","Uy","Uz","SXX","elastic_XX") if structural else ("temperature",)
    rows = []
    for key in keys:
        fld = frame.fields[key]
        mask = active_n if fld.location=="node" else live
        ids = frame.node_ids if fld.location=="node" else frame.element_ids
        used = np.flatnonzero(mask & np.isfinite(fld.data))
        require(len(used)>0,"Native audit needs a finite active field")
        selected = {int(used[0]),int(used[len(used)//2]),int(used[-1]),int(used[np.argmax(np.abs(fld.data[used]))])}
        for i in sorted(selected):
            rows.append({"field":key,"entity":int(ids[i]),"value":float(fld.data[i]),"unit":fld.unit,"location":fld.location})
    return rows


def write_csv(path,rows):
    with path.open("x",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def package(seq, step, destination, *, key=None, material=None, style=None, section=None):
    """Populate one new portable directory; a complete manifest is the final commit."""
    require(type(step) is int and 1 <= step <= seq.dataset.count,"Choose an existing committed frame")
    dest = Path(destination)
    style = style or apdl.Style()
    frame = seq.dataset.frame(step-1)
    valid_frame(frame)
    pair = seq.pairs.get(step)
    structural = frame.displacement is not None
    require(pair is None or (pair.extension=="rst")==structural,"Result and active frame physics differ")
    key = key or ("SXX" if structural else "temperature")
    native = apdl.NATIVE_STRESS if structural else apdl.NATIVE_THERMAL
    fields = frame_fields(seq,frame,key)
    native_plot = pair is not None and key in native
    require(native_plot or key in fields,"This frame does not store the requested physical quantity")
    mask = frame.active & (frame.materials==material) if material is not None else frame.active
    require(mask.any(),"The selected material is inactive at this event")
    overlay = None
    if not native_plot:
        selected = fields[key]
        ids,values,reduction = reduce_external(frame,selected,key,mask)
        label,unit = field_label(key,selected)
        overlay = {"method":"APDL_POST1_ETABLE_OVERLAY" if pair else "APDL_ELEMENT_COLOR_BINS",
                   "reduction":reduction,"location":selected.location,"source":field_origin(key,selected),
                   "ids":ids,"values":values}
        if pair is None:
            overlay["bins"] = [{"color":color,"first":low,"last":high,"count":len(elements)}
                               for color,elements,low,high in apdl.bins(ids,values,style.limits)]
    else:
        label,_,unit = native[key]
    need_bytes = sum(x.size for x in (pair.database,pair.result)) if pair else 0
    require(shutil.disk_usage(Path(__import__("ansys_simulation_agent.portable",fromlist=["ROOT"]).ROOT.anchor)).free > need_bytes+64*1024**2,"Insufficient space to copy the selected result")
    dest.mkdir(parents=True,exist_ok=False)
    report_files = {}
    if pair:
        report_files["wb_model.db"] = copy_native(pair.database,dest/"wb_model.db")
        ext_name = "wb_result."+pair.extension
        report_files[ext_name] = copy_native(pair.result,dest/ext_name)
    else:
        apdl.macro(dest,"wb_geometry.inp",apdl.geometry(frame,structural))
    rows = list(seq.timeline())
    write_csv(dest/"FRAME_MAP.csv",rows)
    data = {"node_ids":frame.node_ids,"element_ids":frame.element_ids,"node_xyz_m":frame.xyz_m,
            "connectivity_zero_based":frame.cells,"material_ids":frame.materials,
            "material_axes_in_global_columns":frame.axes,"active":frame.active}
    if structural:
        data["displacement_m"] = frame.displacement
    np.savez_compressed(dest/"ARCHIVED_FRAME.npz",**data,**{k:f.data for k,f in fields.items()})
    apdl.macro(dest,"wb_active",apdl.select(frame.element_ids[frame.active]))
    apdl.macro(dest,"wb_scope",apdl.select(overlay["ids"] if overlay else frame.element_ids[mask]))
    if overlay:
        write_csv(dest/"DISPLAY_VALUES.csv",[{"element_id":int(i),"display_value":float(v),"unit":unit}
                                             for i,v in zip(overlay["ids"],overlay["values"],strict=True)])
        if pair is None:
            write_csv(dest/"DISPLAY_LEGEND.csv",[item|{"unit":unit} for item in overlay["bins"]])
    if native_plot:
        draw = native[key][1]
    elif pair:
        draw = "PLETAB,WBSTATE,NOAV"
        apdl.macro(dest,"wb_overlay",apdl.element_table(True,overlay["ids"],overlay["values"]))
    else:
        draw = "EPLOT"
        apdl.macro(dest,"wb_colors",apdl.color_display(overlay["ids"],overlay["values"],style.limits))
    initial = ["FINISH","RESUME,wb_model,db","FINISH","/POST1",f"FILE,wb_result,{pair.extension}",
               f"SET,,,,,,,{pair.result_set}"] if pair else ["/INPUT,wb_geometry,inp"]
    physical = f"t={float(Fraction(frame.time)):.9g}s"
    header = f"{'NATIVE' if native_plot else 'ARCHIVED DISPLAY'} {label} [{unit}] {physical}"
    samples = sample_values(frame,structural) if pair else []
    initial.extend(("/INPUT,wb_active,mac","RSYS,0"))
    if pair:
        apdl.macro(dest,"wb_check",apdl.audit_native(pair,[(sample["field"],sample["entity"]) for sample in samples]))
        initial.append("/INPUT,wb_check,mac")
    else:
        initial.extend(("*GET,WBN,NODE,0,COUNT","*GET,WBE,ELEM,0,COUNT",
                        *apdl.print_numbers("wb_geometry_counts",[["WBN","WBE"]])))
    initial.append("/INPUT,wb_scope,mac")
    initial.extend(style.commands(structural and pair is not None))
    if overlay:
        initial.append("/INPUT,wb_overlay,mac" if pair else "/INPUT,wb_colors,mac")
    initial.extend(("*CFOPEN,wb_open_ready,txt","*VWRITE","('WORKBENCH_POST_VIEW_READY')","*CFCLOS"))
    apdl.macro(dest,"wb_load",initial)
    view = (["/POST1","RSYS,0"] if pair else []) + ["/INPUT,wb_plot,mac"]
    apdl.macro(dest,"wb_open",("/INPUT,wb_load,mac","/INPUT,wb_view,mac"))
    toolbar = ["*ABBR,WBVIEW,/INPUT,wb_view,mac","*ABBR,WBPNG,/INPUT,wb_png,mac","*ABBR,WBTIFF,/INPUT,wb_tiff,mac"]
    apdl.macro(dest,"start.ans",("/INPUT,wb_load,mac",*toolbar))
    apdl.macro(dest,"stop.ans",("! Workbench postprocessing session",))
    apdl.macro(dest,"wb_plot",(apdl.title(header),draw))
    apdl.macro(dest,"wb_png",apdl.export_commands("png"))
    apdl.macro(dest,"wb_tiff",apdl.export_commands("tiff"))
    if section:
        require(section[0] in (0,1,2) and math.isfinite(section[1]),"Invalid Cartesian section")
        apdl.macro(dest,"wb_section",apdl.section_commands(*section))
        view.append("/INPUT,wb_section,mac")
    apdl.macro(dest,"wb_view",view)
    if pair:
        for name,(quantity,command,units) in native.items():
            apdl.macro(dest,"plot_"+name.lower(),("/POST1","RSYS,0",apdl.title(f"NATIVE {quantity} [{units}] {physical}"),command))
    manifest = {"schema":SCHEMA,"storage_mode":"NATIVE_COPY" if pair else "ARCHIVED_FIELDS_VISUALIZATION",
        "display_kind":"ANSYS_NATIVE_RESULT" if native_plot else overlay["method"],
        "quantity":key,"display_unit":unit,"result_frame":rows[step-1],"event":frame.event,
        "frame_source":frame.source,"frame_sha256":frame.source_sha256,"dataset":seq.dataset.key,"information":seq.dataset.metadata,
        "native_files":report_files,"material_filter":material,"style":asdict(style),
        "field_definitions":{k:{"unit":f.unit,"location":f.location,"coordinate_system":f.coordinates,"source":field_origin(k,f)}
                             for k,f in fields.items()},
        "frame_measures":{"scientific_active_nodes":int(np.count_nonzero(frame.selection()[0])),
                          "scientific_active_elements":int(np.count_nonzero(frame.active))},
        "native_readback_samples":samples,"external_display":{k:v for k,v in overlay.items()
            if k not in {"ids","values"}} if overlay else None,"coordinates":"SI xyz in global axes; material rotations in columns",
        "generated_post_commands_only":True}
    write_guide(dest,manifest)
    manifest["files"] = {p.name:sha_file(p) for p in dest.iterdir() if p.is_file()}
    project.write_exclusive(dest/MANIFEST,manifest)
    return manifest


def write_guide(dest,manifest):
    info = manifest["result_frame"]
    lines = [
        "# Mechanical APDL 后处理包",
        "",
        f"数据集 {manifest['dataset']} · 事件 {info['event']} · 物理时刻 {info['physical_time_exact_s']} s",
        f"显示量 {manifest['quantity']} · 单位 {manifest['display_unit']} · {manifest['display_kind']}",
        "",
        "将整个目录复制到兼容 ANSYS 环境。推荐纯 ASCII 的独立工作目录。"
        "在交互界面把工作目录设为本目录，然后输入 /INPUT,wb_open,mac。",
        "从工作台打开时，结果在 APDL 启动阶段装载。按界面工具栏的 WBVIEW 显示所选结果。",
        "",
        "FRAME_MAP.csv 保存物理时间、事件和原生结果集的对应。结果集的局部求解时钟可能与工艺时间不同。",
        "ARCHIVED_FRAME.npz 保留活动单元、原始节点号、原始单元号、材料方向及各字段位置。",
        "原生包中的 wb_model.db 和 wb_result.rth 或 wb_result.rst 是一对匹配的归档副本。",
        "",
        "调整视角或色标后，可输入 /INPUT,wb_png,mac 或 /INPUT,wb_tiff,mac 导出当前图像。"
        "原生图片以 APDL 作业名和序号保存于当前工作目录。",
        "/VIEW,1,1,-2,3 设置视向，/EDGE,1,1 显示网格边，"
        "/CONTOUR,1,9,下限,,上限 设置原生色标，/DSCALE,1,倍率 设置结构变形倍率。",
        "截面从 APDL 的 Working Plane 与 PlotCtrls 菜单设置。包内有 wb_section 时可用 /INPUT,wb_section,mac 应用选定截面。",
    ]
    if manifest["external_display"]:
        lines.extend(["","DISPLAY_VALUES.csv 保存实际显示到单元的值，Gauss8 原值保留在 NPZ 中。",
                      "外部状态使用独立 ETABLE 列。没有原生结果集的帧采用分级元素颜色显示，"
                      "图例分界与单位见 DISPLAY_LEGEND.csv。"])
    (dest/"READ_ME.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def export(seq,step,destination,**options):
    return package(seq,step,target_path(destination),**options)


def installations():
    root = Path(str(__import__("ansys_simulation_agent.portable",fromlist=["ANSYS"]).ANSYS/"ansys")).resolve(strict=True)
    exe = root/"bin"/"winx64"/APP
    lmutil = root.parent/"licensingclient"/"winx64"/"lmutil.exe"
    require(exe.is_file() and lmutil.is_file() and root.parent.name.casefold()=="v251","Mechanical APDL 2025 R1 is required")
    return exe,lmutil


def current_license(lmutil):
    endpoint = __import__("ansys_simulation_agent.portable",fromlist=["endpoint"]).endpoint()
    proc = subprocess.run([str(lmutil),"lmstat","-f","ansys","-c",endpoint],capture_output=True,timeout=25,
                          creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    combined = (proc.stdout+proc.stderr).decode("utf-8",errors="replace")
    found = re.search(r"Users of ansys:\s*\(Total of (\d+) licenses? issued;\s*Total of (\d+) licenses? in use\)",combined,re.I)
    require(proc.returncode==0 and found and re.search(r"license server UP",combined,re.I)
            and re.search(r"ansyslmd:\s*UP",combined,re.I),"Official license status for ANSYS Mechanical is unavailable")
    issued,in_use = map(int,found.groups())
    return {"feature":"ansys","issued":issued,"in_use":in_use,"endpoint":endpoint,"observed":combined}


def launch(seq,step,**options):
    """A user-requested interactive post session, with no solve invocation."""
    import psutil

    from ansys_simulation_agent.apdl_platform_smp import runner as smp
    from ansys_simulation_agent.apdl_platform_smp.job import bind_api,process_snapshot

    require(os.name=="nt","Local ANSYS interactive launch requires Windows")
    smp.configure()
    exe,lmutil = installations()
    work = storage.new_run_location("wb_apdl_post")
    storage.guard_runtime_storage(work,run_size_class="smoke",create=False)
    manifest = package(seq,step,work,**options)
    policy = storage.guard_runtime_storage(work,run_size_class="smoke",create=True)
    scratch = Path(policy.temporary_directory)
    profile = scratch/"profile"
    profile.mkdir()
    environ = {k:v for k,v in os.environ.items() if not k.upper().startswith("I_MPI_")}
    environ.update({k:str(scratch) for k in ("TEMP","TMP","TMPDIR")})
    environ.update({k:str(profile) for k in ("APPDATA","LOCALAPPDATA","WIN_PD_OVERRIDE_LOCAL_APPDATA",
                                           "WIN_PD_OVERRIDE_APPDATA","XDG_CACHE_HOME","XDG_DATA_HOME")})
    params = [str(exe),"-g","-smp","-np","1","-p","ansys","-j","wbpost","-dir",str(work),"-s","nostop"]
    with smp.launch_lock():
        active = [name for _,_,name in process_snapshot(bind_api())
                  if re.fullmatch(r"(?:ansys\d*|mapdl|mpiexec|hydra_(?:pmi|bstrap)_proxy)\.exe",name,re.I)]
        require(not active,"Another native APDL session is active. Release the session through its own window first.")
        require(psutil.virtual_memory().available >= 2*1024**3,"Available RAM is insufficient for APDL postprocessing")
        license_info = current_license(lmutil)
        require(license_info["in_use"]<license_info["issued"],"No available Mechanical APDL license")
        environ["ANSYSLMD_LICENSE_FILE"] = license_info["endpoint"]
        for name,digest in manifest["files"].items():
            verified_sha(work/name,digest)
        with (work/"wb_launcher.stdout").open("xb") as out, (work/"wb_launcher.stderr").open("xb") as err:
            process = subprocess.Popen(params,cwd=work,env=environ,stdout=out,stderr=err)
        project.write_exclusive(work/"INTERACTIVE_START.json",{"pid":process.pid,"command":params,"storage":policy.to_dict(),
                                "license_before":license_info,"solver_commands":0})
    return {"work":work,"process":process,"manifest":manifest}


def verify_readback(directory):
    """Verify APDL POST1 values against the saved Workbench frame, not plot extrema."""
    path = Path(directory)
    info = project.load_json(path/MANIFEST)
    metrics = {}
    samples = info["native_readback_samples"]
    if samples:
        row = info["result_frame"]
        ls,sub,clock,n,e = np.loadtxt(path/"wb_set.txt",ndmin=1)
        require(ls==row["native_load_step"] and sub==row["native_substep"]
                and math.isclose(clock,float(Fraction(row["native_local_time_s"])),rel_tol=1e-10,abs_tol=1e-12)
                and n==info["frame_measures"]["scientific_active_nodes"]
                and e==info["frame_measures"]["scientific_active_elements"],
                "The loaded APDL result set did not match native frame identity")
        numbers = np.loadtxt(path/"wb_native_values.txt",ndmin=1)
        require(len(numbers)==len(samples),"APDL native readback is incomplete")
        for item,value in zip(samples,numbers,strict=True):
            k = item["field"]
            error = abs(float(value)-item["value"])
            tolerance = {"temperature":1e-9,"SXX":2e-5,"elastic_XX":1e-12}.get(k,1e-12)
            require(math.isfinite(error) and error<=tolerance,f"APDL native {k} differs by {error}")
            metrics[k] = max(metrics.get(k,0.),error)
        metrics["set"] = {"load_step":int(ls),"substep":int(sub),"local_clock":float(clock),"active_nodes":int(n),"active_elements":int(e)}
    elif info["storage_mode"] == "ARCHIVED_FIELDS_VISUALIZATION":
        n,e = np.loadtxt(path/"wb_geometry_counts.txt",ndmin=1)
        require(n==info["frame_measures"]["scientific_active_nodes"]
                and e==info["frame_measures"]["scientific_active_elements"],"Rebuilt APDL active geometry differs")
        metrics["reconstructed_active_nodes"] = int(n)
        metrics["reconstructed_active_elements"] = int(e)
    if info["display_kind"]=="APDL_POST1_ETABLE_OVERLAY":
        with (path/"DISPLAY_VALUES.csv").open(encoding="utf-8-sig",newline="") as stream:
            expected = [float(row["display_value"]) for row in csv.DictReader(stream)]
        values = np.loadtxt(path/"wb_external_values.txt",ndmin=1)
        require(values.shape==(len(expected),) and np.allclose(values,expected,atol=1e-11,rtol=1e-13),
                "External ETABLE values differ from the archived reduction")
        metrics["external_max_abs_delta"] = float(np.max(np.abs(values-expected)))
        metrics["external_display_elements"] = len(expected)
    return metrics


def chosen_step(seq, *, ordinal=None, event=None, when=None):
    if ordinal is not None:
        require(1 <= ordinal <= len(seq.rows),"The requested frame was not committed")
        return ordinal
    if event:
        matches = [row["frame"] for row in seq.rows if row["event"]==event]
    elif when is not None:
        exact = Fraction(when)
        matches = [row["frame"] for row in seq.rows if Fraction(row["physical_time_exact_s"])==exact]
    else:
        return len(seq.rows)
    require(matches,"There is no saved frame at the specified time or event")
    require(len(matches)==1,"Multiple structure events share that time. Select the exact event ID.")
    return matches[0]


def ready(session,timeout=60):
    process,work = session["process"],session["work"]
    required = work/"wb_open_ready.txt"
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline and process.poll() is None:
        if required.is_file() and required.read_text("ascii").strip()=="WORKBENCH_POST_VIEW_READY":
            err = work/"wbpost.err"
            if err.is_file():
                require(not re.search(rb"\*\*\*\s+ERROR\s+\*\*\*",err.read_bytes()),
                        f"APDL reported an error opening the selected view in {work}")
            return verify_readback(work)
        time.sleep(.25)
    raise RuntimeError(f"APDL graphical readback was not confirmed in {work} (launcher exit {process.poll()})")


def checkpoint_plan(process, *, existing=(), every=0, steps=(), times=()):
    """Derive explicit save marks from the new project's already compiled clock."""
    count = len(process.intervals)
    require(type(every) is int and every>=0,"Checkpoint interval must be a nonnegative integer")
    by_time = {frame.right_s:frame.index for frame in process.intervals}
    requested = {Fraction(str(t)) for t in times}
    require(requested <= by_time.keys(),"Extra native times must match a compiled physical endpoint")
    marks = {1,min(2,count),min(3,count),count,*existing,*steps,*(by_time[t] for t in requested)}
    if every:
        marks.update(range(every,count+1,every))
    require(all(type(i) is int and 1<=i<=count for i in marks),"Checkpoint index lies outside the physical clock")
    nodes, elements = len(process.mesh.node_ids),len(process.mesh.element_ids)
    # Conditional budget used by the Workbench substrate route. Actual native
    # output also depends on surface elements, saved quantities and precision.
    estimate = 8*1024**2 + 512*nodes + 2048*elements
    return {"steps":sorted(marks),"times_exact_s":[str(process.intervals[i-1].right_s) for i in sorted(marks)],
            "estimated_pair_bytes":estimate,"estimated_total_native_bytes":estimate*len(marks),
            "estimated_total_native_GiB":estimate*len(marks)/1024**3,
            "sampling_basis":{"fixed_bytes":8*1024**2,"nodes":nodes,"elements":elements,
                              "bytes_per_node":512,"bytes_per_solid":2048},
            "scope":"Conditional snapshot estimate, separate from solver workspace or a signed resource limit"}
