"""Shared views for the desktop and saved scientific charts."""

from fractions import Fraction
from pathlib import Path

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require

from . import project


COLORS = ("#007E83","#306BC6","#BE5934","#8266B6","#3D845B","#925678")
FACES = np.array([[0,1,2,3],[4,7,6,5],[0,4,5,1],[1,5,6,2],[2,6,7,3],[3,7,4,0]])
SIDE_PAIRS = (([0,3,7,4],[1,2,6,5]),([0,1,5,4],[3,2,6,7]),([0,1,2,3],[4,5,6,7]))


def axes_style(ax):
    ax.set_xlabel("X (mm)",labelpad=5)
    ax.set_ylabel("Y (mm)",labelpad=5)
    ax.set_zlabel("Z (mm)",labelpad=5)
    ax.tick_params(labelsize=8, colors="#34455B")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor("#F1F6FC")
        axis.pane.set_edgecolor("#C8D5E3")


def equal_box(ax, coordinates):
    lo, hi = coordinates.min(axis=0), coordinates.max(axis=0)
    span = hi-lo
    pad = max(span.max()*.025, .008)
    for setter,a,b in zip((ax.set_xlim,ax.set_ylim,ax.set_zlim),lo,hi,strict=True):
        setter(a-pad,b+pad)
    ax.set_box_aspect(span+2*pad)


def outer_faces(conn):
    faces = conn[:,FACES].reshape(-1,4)
    _, keep, counts = np.unique(np.sort(faces,axis=1),axis=0,return_index=True,return_counts=True)
    positions = np.sort(keep[counts == 1])
    return faces[positions], positions//6


def display_scale(values, unit):
    if unit == "K":
        return values-273.15,"°C"
    if unit == "Pa":
        return values*1e-6,"MPa"
    if unit == "m":
        return values*1e6,"µm"
    return values,unit


def plane_polygons(frame,conn,positions,field,axis,cut_mm,selected_values):
    lower,upper = SIDE_PAIRS[axis]
    points = frame.xyz_m[conn]*1000
    bottom,top = points[:,lower[0],axis],points[:,upper[0],axis]
    require(cut_mm is not None and float(bottom.min()) <= cut_mm <= float(top.max()),"Slice coordinate is outside the active region")
    include = (bottom <= cut_mm) & (top > cut_mm)
    if cut_mm == float(top.max()):
        include = top == cut_mm
    ratio = ((cut_mm-bottom[include])/(top[include]-bottom[include]))[:,None,None]
    p = positions[conn[include]]
    polygons = p[:,lower]*(1-ratio)+p[:,upper]*ratio
    if field.location == "node":
        v = field.data[conn[include]]
        portion = ratio[:,:,0]
        values = (v[:,lower]*(1-portion)+v[:,upper]*portion).mean(axis=1)
    else:
        values = selected_values[include]
    return polygons,values


def draw_field(fig,frame,name,*,material=None,mesh=True,scale=0.,section=None,limits=None,view=None):
    from matplotlib import colormaps
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    nodes, active = frame.selection(material)
    conn = frame.cells[active]
    require(len(conn)>0,"The selected material has no active solid at this event")
    require(np.isfinite(scale) and scale >= 0,"The deformation scale must be finite and nonnegative")
    field = frame.fields[name]
    coordinates = frame.xyz_m*1000
    position = coordinates if frame.displacement is None else coordinates+frame.displacement*(1000*scale)
    per_cell = field.data[active] if field.location != "node" else None
    if field.location == "gauss8":
        count = np.isfinite(per_cell).sum(axis=1)
        per_cell = np.divide(np.nansum(per_cell,axis=1),count,out=np.full(len(count),np.nan),where=count>0)
    if section is None:
        faces,parent = outer_faces(conn)
        polygons = position[faces]
        if field.location == "node":
            v = field.data[faces]
            count = np.isfinite(v).sum(axis=1)
            vals = np.divide(np.nansum(v,axis=1),count,out=np.full(len(count),np.nan),where=count>0)
        else:
            vals = per_cell[parent]
    else:
        polygons,vals = plane_polygons(frame,conn,position,field,*section,per_cell)
    vals,unit = display_scale(vals,field.unit)
    good = np.isfinite(vals)
    require(good.any(),"No finite samples on the displayed surface or slice")
    lo, hi = limits or (float(vals[good].min()),float(vals[good].max()))
    require(np.isfinite([lo,hi]).all() and lo <= hi,"Fixed colour limits must be finite and ordered")
    if lo == hi:
        pad = max(abs(lo)*.005,1e-8)
        lo,hi = lo-pad,hi+pad
    cm = colormaps["viridis" if lo >= 0 or hi <= 0 or field.unit == "K" else "coolwarm"]
    norm = Normalize(lo,hi)
    fig.clear()
    ax = fig.add_subplot(projection="3d")
    ax.set_proj_type("ortho")
    ax.add_collection3d(Poly3DCollection(polygons[good],facecolors=cm(norm(vals[good])),
                                       linewidths=.25 if mesh else 0,edgecolors="#1C344F" if mesh else "none"))
    if frame.displacement is not None and scale > 0 and section is None:
        ax.add_collection3d(Poly3DCollection(coordinates[faces],facecolors=(0.,0.,0.,0.),edgecolors="#8292A5",linewidths=.35))
    axes_style(ax)
    equal_box(ax,np.vstack((position[nodes],coordinates[nodes])))
    ax.view_init(elev=23,azim=-55) if view is None else ax.view_init(elev=view[0],azim=view[1])
    bar = fig.colorbar(ScalarMappable(norm=norm,cmap=cm),ax=ax,shrink=.64,pad=.06)
    bar.set_label(f"{field.label} ({unit})")
    support = {"node":"节点值 → 显示面平均", "element":"单元值", "gauss8":"8积分点平均显示"}[field.location]
    axes_time = f"{float(Fraction(frame.time)):.6g} s"
    ax.set_title(f"{frame.event}   /   {axes_time}   /   {support}",loc="left",fontsize=9,color="#34455B",pad=8)
    fig.subplots_adjust(left=.015,right=.95,bottom=.05,top=.91)
    return ax


def draw_path(fig, process, color_by="material"):
    from matplotlib import colormaps
    from matplotlib.colors import Normalize
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from matplotlib.cm import ScalarMappable

    inv = process.get("process", process)
    xyz = np.asarray(inv["nodes"])*1000
    cells = np.asarray(inv["connectivity_1_based"])-1
    rows = inv["material_regions"]
    labels = [r[color_by] for r in rows] if color_by != "birth" else []
    names = sorted(set(labels)) if color_by != "birth" else []
    ordered = {m:i for i,m in enumerate(names)}
    faces,owner = outer_faces(cells)
    fig.clear()
    ax = fig.add_subplot(projection="3d")
    ax.set_proj_type("ortho")
    if color_by == "birth":
        steps = np.asarray([r["first_active_increment"] for r in rows])
        cm,norm = colormaps["viridis"],Normalize(0,max(1,steps.max()))
        shades = cm(norm(steps[owner]))
        fig.colorbar(ScalarMappable(norm=norm,cmap=cm),ax=ax,shrink=.64,pad=.11).set_label("首次活动步")
    else:
        from matplotlib.colors import to_rgba
        shades = [to_rgba(COLORS[ordered[labels[i]]%len(COLORS)],.20) for i in owner]
    ax.add_collection3d(Poly3DCollection(xyz[faces],facecolors=shades,edgecolors="#A7BBCD",linewidths=.30))
    for i, motion in enumerate(inv["motions"],1):
        p = np.asarray(motion["points_m"])*1000
        track = motion["track"]
        color = "#8194A8" if track is None else COLORS[(track["material"]-1)%len(COLORS)]
        if len(p)>1:
            ax.plot(*p.T,color=color,linewidth=2.3 if track else 1.2,linestyle="-" if track else "--",zorder=9)
            ax.text(*p[len(p)//2],str(i),fontsize=8,color="#172A45",zorder=10)
        else:
            ax.scatter(*p[0],marker="s" if motion["kind"]=="release" else ".",color=color,s=22)
    centers = xyz[cells].mean(axis=1)
    local = np.array([row["axes_in_global_columns"] for row in rows])[:,:,0]
    idx = np.arange(0,len(rows),max(1,len(rows)//64))
    ax.quiver(*centers[idx].T,*local[idx].T,length=max(np.ptp(xyz[:,0])*.055,.10),color="#233B5C",linewidth=.66)
    if names:
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=COLORS[ordered[label]%len(COLORS)],label=f"{label}") for label in names][:12],
                  title={"material":"材料", "track":"道", "layer":"层"}[color_by],fontsize=8,loc="upper right",
                  frameon=False)
    axes_style(ax)
    equal_box(ax,xyz)
    ax.view_init(23,-55)
    fig.subplots_adjust(left=.02,right=.94,bottom=.05,top=.94)
    return ax


def draw_traces(fig, series, xlabel, ylabel):
    fig.clear()
    ax = fig.add_subplot()
    for i,(label,x,y) in enumerate(series):
        ax.plot(x,y,label=label,color=COLORS[i%len(COLORS)],linewidth=1.55,linestyle=("-","--","-.",":")[i%4])
    ax.set(xlabel=xlabel,ylabel=ylabel)
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.22)
    if len(series)>1:
        ax.legend(frameon=False,loc="best",fontsize=9)
    fig.subplots_adjust(left=.15,right=.97,bottom=.15,top=.95)
    return ax


def draw_bpr_sources(fig,dataset,step):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    model=dataset.reader.model
    frame=dataset.frame(step-1)
    xyz=frame.xyz_m*1000
    live=frame.cells[frame.active]
    faces,_=outer_faces(live)
    fig.clear()
    ax=fig.add_subplot(projection="3d")
    ax.set_proj_type("ortho")
    ax.add_collection3d(Poly3DCollection(xyz[faces],facecolors=(.47,.61,.72,.60),edgecolors="none"))
    z=float(frame.xyz_m.max(axis=0)[2])*1000
    locations=[]
    for i,beam in enumerate(model.sources):
        color=COLORS[i%len(COLORS)]
        x,y=[float(v)*1000 for v in model.beam_center(step,beam)]
        x0=float(model.x0+beam.dx)*1000
        end=float(model.x0+model.length+beam.dx)*1000
        ax.plot([x0,end],[y,y],[z,z],color=color,linewidth=1.6,linestyle="-" if beam.name=="A" else "--",
                label=f"{beam.name} · {beam.effective:.6g} W")
        ax.scatter(x,y,z+.02,color=color,s=50,depthshade=False)
        ax.text(x,y,z+.21,beam.name,color="#172B43",fontsize=9)
        locations.append((beam.name,x,y,float(beam.radius)*1000,beam.effective))
    axes_style(ax)
    display=np.array([[0,-2.,0],[float(model.length+max(b.dx for b in model.sources))*1000,2.,z+.4]])
    equal_box(ax,display)
    ax.view_init(34,-72)
    ax.set_title(f"第 {step} 步 · {float(Fraction(frame.time)):.4g} s · 双束位置为表面投影",fontsize=10,loc="left")
    ax.legend(loc="upper right",frameon=False,fontsize=8)
    fig.subplots_adjust(left=.04,right=.97,top=.92,bottom=.04)
    return frame,locations


def export_figure(fig,path):
    target = project.output_directory(path)
    require(target.suffix.lower() in {".png",".pdf"} and not target.exists(),"Use a fresh PNG or PDF filename")
    target.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(Path(target),dpi=330,facecolor="white",bbox_inches="tight")
    return target
