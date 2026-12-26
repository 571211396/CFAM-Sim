"""Top and side views of the footprints and active faces used by the APDL compiler."""

from bisect import bisect_right
from fractions import Fraction
from math import cos, sin, tau

import numpy as np

from ansys_simulation_agent.apdl_workbench_v11 import production as archived

from .beams import NozzleClock


class CompiledPreview:
    def __init__(self, process, laser):
        self.process, self.laser = process, laser
        self.lefts = [float(f.left_s) for f in process.intervals]
        self.end = float(process.intervals[-1].right_s)
        self.routes = [(m.kind, np.asarray(m.points_m)*1000) for m in process.motions if len(m.points_m)>1]
        corners = process.mesh.node_xyz_m[process.mesh.connectivity]
        self.lower, self.upper = corners.min(axis=1), corners.max(axis=1)
        self.initial = process.mesh.first_active_step==0
        self.nozzle = NozzleClock(process.motions, [{} for _ in process.motions])

    def snapshot(self, seconds):
        process = self.process
        frame = process.intervals[max(0, bisect_right(self.lefts, seconds)-1)]
        motion = process.motions[frame.motion]
        when = max(frame.left_s, min(frame.right_s, Fraction(str(seconds))))
        audit = frame.source_audit
        sample = Fraction(audit["sample_s"]) if "sample_s" in audit else (frame.left_s+frame.right_s)/2
        faces_by_key = {(f.element_id,f.face_number):f for f in frame.convection_faces}
        if "sources" in audit:
            rows = audit["sources"]
            heading = audit["heading_xy"]
        else:
            center, yaw = self.nozzle.pose(frame.motion,sample)
            radius = self.laser["radius_m"]
            rows = [{"id":"旧版单束", "spot_reference_m":center, "center_intercept_m":None,
                     "radii_m":(radius,radius),"angle_rad":0., "cutoff_radius_ratio":self.laser["cutoff_sigma"],
                     "emitting":motion.laser_W>0, "P_FE_applied_total_W":audit["P_FE_applied_total_W"],
                     "faces":[{"element":e,"face":s} for e,s in frame.heat]}] if motion.laser_W else []
            heading = None if yaw is None else (cos(yaw),sin(yaw))
        if audit.get("evidence") == "UNIT_GEOMETRIC_RESPONSE":
            loaded = sorted({(row["element"],row["face"]) for beam in rows for row in beam["faces"]})
        else:
            loaded = sorted(frame.heat)
        face_xyz = process.mesh.node_xyz_m[np.asarray([faces_by_key[key].node_ids for key in loaded], dtype=int)-1] if loaded else []
        regions = [(self.lower[mask],self.upper[mask]) for mask in (self.initial,frame.active&~self.initial,~frame.active,frame.born)]
        return {"step":frame.index,"left_s":frame.left_s,"right_s":frame.right_s,"sample_s":sample,
                "nozzle_m":motion.position_at(when), "nozzle_sample_m":audit.get("nozzle_m",motion.position_at(sample)),
                "heading_xy":heading,
                "kind":motion.kind,"width_m":motion.track.width_m if motion.track else None,"beams":rows,
                "loaded_xyz":face_xyz,"new_count":int(frame.born.sum()),"active_count":int(frame.active.sum()),
                "evidence":audit.get("evidence","CONFIGURED_EFFECTIVE_LOAD"),"regions":regions}


class ProductionPreview:
    def __init__(self, path):
        _, record, reader = archived.load(path)
        self.case = reader.model
        self.timeline = archived.timeline(record,reader)
        case = self.case
        self.end = float(case.dt*case.steps)
        self.z = float(case.base+case.height)
        self.cy = float(case.y0+case.width/2)
        self.start = (float(case.x0),self.cy,self.z)
        self.routes = [("deposit",np.asarray([self.start,self.position(self.end)])*1000)]
        self.cached_loads = None

    def position(self, seconds):
        c = self.case
        return (float(c.x0)+min(float(c.print_time),seconds)*float(c.speed),self.cy,self.z)

    def loads(self, step):
        if self.cached_loads is not None and self.cached_loads[0]==step:
            return self.cached_loads[1]
        c = self.case
        columns = c.columns(step)
        combined, ledgers = c.heating(step,columns)
        faces = c.mesh.node_coordinates_m[c.conn[np.array(list(combined),dtype=int)-1,4:]]
        rows = []
        for source, ledger in zip(c.sources,ledgers,strict=True):
            x,y = self.timeline[step-1]["source_xy_m"][source.name]
            x_front = float(c.mesh.x_coordinates_m[columns])
            z_hit = None
            if c.x0 <= x <= c.x0+c.length and c.y0 <= y <= c.y0+c.width:
                z_hit = self.z if columns>0 and x<=x_front else float(c.base)
            rows.append({"id":source.name,"spot_reference_m":(x,y,None),"radii_m":(source.radius,source.radius),
                         "angle_rad":0.,"cutoff_radius_ratio":source.cutoff,"emitting":ledger["effective_W"]>0,
                         "P_FE_applied_total_W":ledger["applied_W"],"center_intercept_m":None if z_hit is None else (x,y,z_hit)})
        self.cached_loads = (step,(faces,rows))
        return self.cached_loads[1]

    def snapshot(self, seconds):
        c = self.case
        step = min(c.steps,int(seconds/float(c.dt))+1)
        n = c.columns(step)
        prior = c.columns(step-1)
        x, front, x_end = (float(c.mesh.x_coordinates_m[i]) for i in (0,n,c.nx))
        y, y_end = float(c.y0),float(c.y0+c.width)
        z_old = float(c.base)

        def box(a,b,low,high):
            return (np.array([(a,y,low)]),np.array([(b,y_end,high)])) if b>a else (np.empty((0,3)),np.empty((0,3)))

        regions = [box(x,x_end,0.,z_old),box(x,front,z_old,self.z),box(front,x_end,z_old,self.z),
                   box(float(c.mesh.x_coordinates_m[prior]),front,z_old,self.z)]
        loaded, rows = self.loads(step)
        sample = c.sample(step,c.heat_phase)
        return {"step":step,"left_s":(step-1)*c.dt,"right_s":step*c.dt,"sample_s":sample,
                "nozzle_m":self.position(seconds),"nozzle_sample_m":self.position(float(sample)),"heading_xy":(1.,0.),
                "kind":"deposit", "width_m":float(c.width),"beams":rows,"loaded_xyz":loaded,
                "new_count":(n-prior)*c.ny*c.nnew,"active_count":c.nx*c.ny*c.nbase+n*c.ny*c.nnew,
                "evidence":"FROZEN_BPR_RIGHT_ENDPOINT","regions":regions}


def rectangles(lower, upper, axes):
    a,b = axes
    return np.stack([lower[:,(a,b)],np.column_stack((upper[:,a],lower[:,b])),upper[:,(a,b)],
                     np.column_stack((lower[:,a],upper[:,b]))],axis=1)*1000


def draw(figure, preview, snapshot, horizontal=0):
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib import colormaps

    figure.clear()
    top, side = figure.subplots(2,1)
    shades = [("已有材料", "#C6D3E1", "#7E93AB"),("已沉积", "#88C9BE", "#337F77"),
              ("未出生", "none", "#AB6FAA"),("本增量出生", "#DDF4EA", "#14665E")]
    for ax,axes in ((top,(0,1)),(side,(horizontal,2))):
        for (_,fill,edge),(lo,hi) in zip(shades,snapshot["regions"],strict=True):
            verts = rectangles(lo,hi,axes)
            if len(verts):
                ax.add_collection(PolyCollection(verts,facecolors=fill,edgecolors=edge,linewidths=.55,
                                  linestyles="dashed" if fill=="none" else "solid",alpha=.76))
        for kind, points in preview.routes:
            ax.plot(points[:,axes[0]],points[:,axes[1]],color="#4B6076" if kind=="deposit" else "#9DAAB6",
                    lw=1.,ls="-" if kind=="deposit" else "--",alpha=.85)
        loaded = np.asarray(snapshot["loaded_xyz"])
        if len(loaded):
            if ax is top:
                ax.add_collection(PolyCollection(loaded[:,:,:2]*1000,facecolors="#EDAE49",edgecolors="#9A500F",
                                                  linewidths=.35,alpha=.76,zorder=4))
            else:
                lower, upper = (f(loaded[:,:,horizontal],axis=1)*1000 for f in (np.min,np.max))
                height = loaded[:,0,2]*1000
                lines = np.stack((np.column_stack((lower,height)),np.column_stack((upper,height))),axis=1)
                ax.add_collection(LineCollection(lines,colors="#B65E12",linewidths=2.1,zorder=4))
        point = np.asarray(snapshot["nozzle_m"])*1000
        sample = np.asarray(snapshot["nozzle_sample_m"])*1000
        ax.scatter(point[axes[0]],point[axes[1]],marker="o",s=40,c="#202E42",zorder=8)
        ax.scatter(sample[axes[0]],sample[axes[1]],marker="+",s=85,c="#202E42",zorder=7)
        ax.set_xlabel(f"{'XYZ'[axes[0]]} (mm)")
        ax.set_ylabel(f"{'XYZ'[axes[1]]} (mm)")
        ax.grid(alpha=.16)
        ax.set_axisbelow(True)
    heading = snapshot["heading_xy"]
    if heading is not None:
        direction = np.asarray(heading)
        if snapshot["width_m"]:
            ends = point[:2]+np.outer([-500*snapshot["width_m"],500*snapshot["width_m"]],[-direction[1],direction[0]])
            top.plot(*ends.T,color="#202E42",lw=2.,zorder=7)
        arrow = .05*max(1., *(abs(b-a) for a,b in (top.get_xlim(),top.get_ylim())))
        top.annotate("",point[:2]+arrow*direction,point[:2],arrowprops={"arrowstyle":"->","color":"#202E42","lw":1.8},zorder=8)
    labels = [Patch(facecolor=fc,edgecolor=ec,label=label) for label,fc,ec in shades]
    response = snapshot["evidence"]=="UNIT_GEOMETRIC_RESPONSE"
    labels += [Patch(facecolor="#EDAE49",label="单位功率命中面" if response else "当前增量受热面"),
               Line2D([],[],marker="o",color="#202E42",linestyle="none",label="喷嘴与名义前沿"),
               Line2D([],[],marker="+",color="#202E42",linestyle="none",label="载荷采样喷嘴位置")]
    angles = np.linspace(0,tau,100)
    for i,beam in enumerate(snapshot["beams"]):
        ref = beam["spot_reference_m"]
        if ref is None:
            continue
        color = colormaps["Dark2"](i%8)
        alpha = 1. if beam["emitting"] else .38
        x,y = np.asarray(ref[:2])*1000
        rx,ry = np.asarray(beam["radii_m"])*1000
        yaw = beam["angle_rad"]
        u, v = rx*np.cos(angles), ry*np.sin(angles)
        dx,dy = u*cos(yaw)-v*sin(yaw),u*sin(yaw)+v*cos(yaw)
        top.plot(x+dx,y+dy,color=color,alpha=alpha,lw=1.5)
        top.plot(x+dx*beam["cutoff_radius_ratio"],y+dy*beam["cutoff_radius_ratio"],color=color,alpha=alpha,ls=":",lw=.9)
        top.scatter(x,y,marker="x",s=30,c=[color],alpha=alpha,zorder=6)
        if ref[2] is not None:
            side.scatter(ref[horizontal]*1000,ref[2]*1000,marker="x",s=34,c=[color],alpha=alpha,zorder=6)
        hit = beam["center_intercept_m"]
        if hit is not None:
            side.scatter(hit[horizontal]*1000,hit[2]*1000,marker="v",s=30,c=[color],alpha=alpha,zorder=6)
        unit = "W/W" if response else "W"
        mapped = f"{beam['P_FE_applied_total_W']:.5g} {unit}" if beam["emitting"] else "关闭"
        labels.append(Line2D([],[],color=color,alpha=alpha,label=f"{beam['id']} · {mapped}"))
    top.set_title("俯视 XY · 实线 1/e²，点线为积分截断")
    side.set_title(f"侧视 {'XZ' if horizontal==0 else 'YZ'} · × 为光斑参考高度，▼ 为中心命中表面")
    top.set_aspect("equal",adjustable="box")
    figure.legend(handles=labels,loc="outside upper center",ncols=min(4,len(labels)),frameon=False,fontsize=9)
    return top, side


def open_dialog(parent, preview):
    import tkinter as tk
    from tkinter import ttk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    from matplotlib.figure import Figure

    window = tk.Toplevel(parent)
    window.title("喷嘴、沉积前沿与激光载荷")
    window.geometry("1120x820")
    dock = ttk.Frame(window,padding=8)
    dock.pack(fill="x")
    stamp = ttk.Label(dock)
    stamp.pack(fill="x")
    controls = ttk.Frame(dock)
    controls.pack(fill="x",pady=(4,0))
    ttk.Label(controls,text="物理时间 (s)").pack(side="left")
    value = tk.DoubleVar(window,value=preview.end/2)
    section = tk.StringVar(window,value="XZ")
    figure = Figure(layout="constrained")
    canvas = FigureCanvasTkAgg(figure,master=window)
    pending = None

    def render():
        nonlocal pending
        pending = None
        seconds = max(0.,min(value.get(),preview.end))
        resolved = preview.snapshot(seconds)
        draw(figure,preview,resolved,0 if section.get()=="XZ" else 1)
        designation = {"UNIT_GEOMETRIC_RESPONSE":"单位功率几何响应", "FROZEN_BPR_RIGHT_ENDPOINT":"BPR 冻结右端采样"}.get(
                       resolved["evidence"],"已编译表面载荷")
        stamp.configure(text=f"t={seconds:.6f} s · 第 {resolved['step']} 步 · 载荷采样 {float(resolved['sample_s']):.6f} s · "
                             f"{resolved['kind']} · 活动 {resolved['active_count']:,} · 出生 {resolved['new_count']:,} · {designation}")
        canvas.draw_idle()

    def refresh(*_):
        nonlocal pending
        if pending is None:
            pending = window.after(35,render)

    def close():
        if pending is not None:
            window.after_cancel(pending)
        window.destroy()

    slider = ttk.Scale(controls,from_=0.,to=preview.end,variable=value,command=refresh)
    slider.pack(side="left",fill="x",expand=True,padx=8)
    horizontal = ttk.Combobox(controls,textvariable=section,state="readonly",values=("XZ","YZ"),width=5)
    horizontal.pack(side="right")
    horizontal.bind("<<ComboboxSelected>>",refresh)
    NavigationToolbar2Tk(canvas,window).update()
    canvas.get_tk_widget().pack(fill="both",expand=True)
    window.protocol("WM_DELETE_WINDOW",close)
    render()
    return window
