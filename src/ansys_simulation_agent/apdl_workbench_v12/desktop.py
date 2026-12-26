"""Desktop controls over the V1.2 compiler and the preserved execution APIs."""

from copy import deepcopy
from fractions import Fraction
import os
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from uuid import uuid4

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_platform_phase6 import cases
from ansys_simulation_agent.apdl_workbench import desktop, native, project, results, visual
from ansys_simulation_agent.apdl_workbench_v11 import desktop as previous

from . import (VERSION, apdl_post, apdl_post_macros, cli, laser_editor, laser_preview, laser_release, laser_study,
               laser_workflow, model, native_results, production, research, robot)


POST_CHOICES = {"跟随当前结果":"", "原生热流（若已写出）":"native_tf", "原生温度梯度（若已写出）":"native_tg",
                "由温度重建热流":"derived_flux", "由温度重建梯度":"derived_grad", "原生变形":"deformed"}


class Workbench(previous.Workbench):
    def __init__(self,root):
        self.backend_choice = tk.StringVar(root,value="AUTO")
        self.compilation = None
        self.apdl_result_context = None
        super().__init__(root)
        root.title(f"APDL 科研工作台 {VERSION}")
        for label in root.winfo_children()[0].winfo_children():
            if label.cget("text") == f"V{previous.VERSION}":
                label.configure(text=f"V{VERSION}")

    def research_page(self):
        super().research_page()
        page = self.pages["research"]
        dock = ttk.LabelFrame(page,text="生产建模与档案比较",padding=9)
        dock.pack(fill="x",pady=6,before=self.research_text)
        self.backend_selector = ttk.Combobox(dock,textvariable=self.backend_choice,values=model.ROUTES[:3],
                                             state="readonly",width=21)
        self.backend_selector.pack(side="left",padx=(0,8))
        self.backend_selector.bind("<<ComboboxSelected>>",lambda _event:self.select_backend())
        for label, action in (("编译生产计划",self.production_compile_dialog),("指定层和出生步",self.birth_dialog)):
            self.button(dock,label,action)
        lasers = ttk.LabelFrame(page,text="激光科研与设备",padding=9)
        lasers.pack(fill="x",pady=6,before=self.research_text)
        self.button(lasers,"激光对照与参数扫描",self.laser_study_dialog)

    def execution_page(self):
        super().execution_page()
        pane = self.pages["execution"]
        bar = ttk.Frame(pane)
        bar.pack(fill="x",before=self.run_text,pady=(0,6))
        self.button(bar,"原生检查点设置",self.apdl_checkpoints)

    def path_page(self):
        super().path_page()
        page = self.pages["path"]
        preview_buttons = next(child for child in page.winfo_children()
                               if isinstance(child,ttk.Frame) and any(isinstance(w,ttk.Button) for w in child.winfo_children()))
        self.button(preview_buttons,"喷嘴与激光载荷",self.laser_preview_dialog)

    def laser_preview_dialog(self):
        if self.production_path:
            return laser_preview.open_dialog(self.root,laser_preview.ProductionPreview(self.production_path))
        if self.doc and self.doc.get("project_id")=="demo_bpr":
            key = self.dataset.key if self.dataset and self.dataset.key in self.doc["archive"]["datasets"] else "bpr150"
            source = project.PROJECT/"workbench/v11/projects"/f"{key}.production.apdl.json"
            return laser_preview.open_dialog(self.root,laser_preview.ProductionPreview(source))
        require(self.doc is not None and "archive" not in self.doc,"请选择可编译的本地项目")
        doc, compiled = self.compile_current()
        return laser_preview.open_dialog(self.root,laser_preview.CompiledPreview(compiled[0],doc["laser"]))

    def source_dialog(self):
        require(self.production_path is None and "archive" not in self.doc,"归档项目使用冻结热源预览")
        original = self.edit_form()
        original_identity = project.identity(original)
        directory = self.path.parent if self.path else desktop.LIBRARY
        def action(editor,draft,apply):
            def done(compiled):
                if not editor.window.winfo_exists():
                    return
                if apply:
                    require(self.doc is original and project.identity(self.edit_form())==original_identity,
                            "主窗口的项目已更改，请重新打开激光编辑器")
                    self.doc = draft
                    self.compilation = ((project.identity(draft),directory),compiled)
                    self.sync_laser_fields()
                    editor.window.destroy()
                    self.status.set("已应用激光与打印头设置。保存项目后使用。")
                else:
                    laser_preview.open_dialog(editor.window,laser_preview.CompiledPreview(compiled[0],draft["laser"]))
            return self.task("正在编译当前光束、喷嘴和受照面",lambda:model.compile_document(draft,directory),done)
        return laser_editor.LaserEditor(self.root,laser_workflow.editable_document(original),directory,action)

    def laser_study_dialog(self):
        require(self.production_path is None and "archive" not in self.doc,"请选择可编辑的含激光项目")
        doc = laser_workflow.editable_document(self.edit_form())
        original_path = self.path
        directory = original_path.parent if original_path else desktop.LIBRARY
        def preview(dialog,trial):
            def done(compiled):
                if dialog.window.winfo_exists():
                    window = laser_preview.open_dialog(dialog.window,laser_preview.CompiledPreview(compiled[0],trial["laser"]))
                    window.title(f"喷嘴与激光载荷 · {trial['project_id']}")
            return self.task("正在编译所选工况的实际受照面",lambda:model.compile_document(trial,directory),done)
        def save(dialog,specs,target):
            def done(info):
                if dialog.window.winfo_exists():
                    dialog.saved(info)
                self.report_research(info)
            return self.task("正在编译并保存独立激光工况",
                             lambda:laser_workflow.save_study(doc,directory,specs,target,origin=original_path),done)
        return laser_study.LaserStudy(self.root,doc,preview,save,self.open)

    def results_page(self):
        super().results_page()
        pane = self.pages["results"]
        plot = next(child for child in pane.winfo_children() if isinstance(child,ttk.Panedwindow))
        bar = ttk.Frame(pane)
        bar.pack(fill="x",before=plot,pady=(3,0))
        self.apdl_quantity = tk.StringVar(value=next(iter(POST_CHOICES)))
        self.combo(bar,self.apdl_quantity,tuple(POST_CHOICES),lambda:None,20)
        self.button(bar,"按时间或事件定位",self.apdl_find_frame)
        self.button(bar,"在 APDL 中打开",self.apdl_open_dialog)
        self.button(bar,"导出 APDL 原生结果包",self.apdl_export_dialog)

    def open_result(self,candidate,evidence,digest):
        if laser_release.follows(candidate):
            data = native_results.open_native(candidate,evidence,digest)
            self.candidate, self.native_evidence = Path(candidate).resolve(), Path(evidence).resolve()
            self.use_dataset(data)
        else:
            data = super().open_result(candidate,evidence,digest)
        self.apdl_result_context = (data,{"candidate":str(Path(candidate).resolve()),
                                         "evidence":str(Path(evidence).resolve()),"index":digest})
        return data

    def use_dataset(self,dataset):
        self.apdl_quantity.set(next(iter(POST_CHOICES)))
        return super().use_dataset(dataset)

    def apdl_origin(self):
        require(self.dataset is not None,"请先打开一个已提交的原生结果或冻结归档")
        source = self.dataset.source if hasattr(self.dataset,"source") else self.dataset
        if isinstance(source,results.BprDataset) or type(source) is results.Phase6Dataset:
            return {"archive":source.key}
        require(self.apdl_result_context and self.apdl_result_context[0] is self.dataset,
                "该结果缺少独立原生证据索引")
        return self.apdl_result_context[1]

    def apdl_find_frame(self):
        origin = self.apdl_origin()
        selection = simpledialog.askstring("定位结果事件","输入精确物理时间（秒，可用分数）或事件 ID。",parent=self.root)
        if not selection or not selection.strip():
            return
        selection = selection.strip()
        dataset = self.dataset
        def resolve():
            with apdl_post.sequence(**origin) as seq:
                if any(row["event"]==selection for row in seq.rows):
                    return apdl_post.chosen_step(seq,event=selection)
                return apdl_post.chosen_step(seq,when=selection)
        def show(step):
            if self.dataset is dataset:
                self.frame_index.set(str(step))
                self.show_frame()
                self.status.set(f"已定位 {self.frame.event} · {self.frame.time} s")
        self.task("正在核对物理时钟与事件索引",resolve,show)

    def apdl_selection(self):
        origin = self.apdl_origin()
        frame = self.show_frame()
        current,material = self.field_selection()
        key = POST_CHOICES[self.apdl_quantity.get()] or current
        limits = None
        if key==current and self.clim.get().strip():
            values = [float(x) for x in self.clim.get().split(",")]
            gain,offset = {"K":(1.,273.15),"Pa":(1e6,0.),"m":(1e-6,0.)}.get(frame.fields[key].unit,(1.,0.))
            limits = tuple(x*gain+offset for x in values)
        style = apdl_post_macros.Style(edges=self.show_mesh.get(),
                                      deform=float(self.deform.get()) if frame.displacement is not None else None,
                                      limits=limits)
        selected_slice = self.slice_axis.get()
        section = ("XYZ".index(selected_slice),float(self.slice_mm.get())/1000) if selected_slice in ("X","Y","Z") else None
        return origin,frame.index+1,{"key":key,"material":material,"style":style,"section":section}

    def apdl_open_dialog(self):
        origin,step,options = self.apdl_selection()
        def open_native():
            with apdl_post.sequence(**origin) as seq:
                session = apdl_post.launch(seq,step,**options)
                return {"work":str(session["work"]),"check":apdl_post.ready(session),"pid":session["process"].pid}
        self.task("正在核对结果副本并打开交互式 APDL",open_native,
                  lambda data:self.status.set(f"APDL 已载入结果 · 使用工具栏 WBVIEW 显示 · {data['work']}"))

    def apdl_export_dialog(self):
        origin,step,options = self.apdl_selection()
        parent = filedialog.askdirectory(parent=self.root,title="选择 工作区所在卷结果包保存位置",initialdir=desktop.WORKBENCH)
        if not parent:
            return
        destination = Path(parent)/f"apdl_post_frame_{step:04d}_{uuid4().hex[:8]}"
        def export():
            with apdl_post.sequence(**origin) as seq:
                return apdl_post.export(seq,step,destination,**options)
        def done(info):
            name = "APDL 原生结果包" if info["storage_mode"]=="NATIVE_COPY" else "APDL 归档重建显示包"
            self.status.set(f"{name}已导出 · {destination}")
        self.task("正在生成 APDL 后处理包及事件索引",export,
                  done)

    def apdl_checkpoints(self):
        require(self.production_path is None and "archive" not in self.doc,"冻结运行的检查点由原签名决定")
        doc,compiled = self.compile_current()
        require(compiled[1] is not None,"几何预览没有可保存的原生检查点")
        dialog = simpledialog.askstring("原生结果留存","输入步距 | 额外步号 | 精确物理时间。多项用逗号分隔。",
                                       initialvalue="0 | |",parent=self.root)
        if dialog is None:
            return
        every,steps,times = (p.strip() for p in dialog.split("|"))
        policy = apdl_post.checkpoint_plan(compiled[0],existing=doc["solver"].get("checkpoint_steps",()),
                    every=int(every or 0),steps=[int(x) for x in steps.split(",") if x.strip()],
                    times=[x.strip() for x in times.split(",") if x.strip()])
        self.doc["solver"]["checkpoint_steps"] = policy["steps"]
        self.compilation = None
        self.show_execution(policy)
        self.status.set("已应用原生检查点计划。保存项目后再编译和发布。")

    def open(self,path):
        super().open(path)
        if self.production_path:
            self.backend_choice.set(project.load_json(self.production_path)["backend"])
            self.backend_selector.configure(state="disabled")
        self.compilation = None

    def save(self,path):
        require(not Path(path).resolve().is_relative_to(desktop.WORKBENCH/"v12/acceptance"),
                "已发布示例请保存到独立用户项目目录")
        return super().save(path)

    def save_dialog(self):
        if self.path and self.path.resolve().is_relative_to(desktop.WORKBENCH/"v12/acceptance"):
            path = self.choose_save(".apdl.json",self.doc["project_id"]+".apdl.json",[("Workbench 项目","*.apdl.json")])
            return self.save(path) if path else None
        return super().save_dialog()

    def load_doc(self,doc,path=None):
        restricted = doc.get("geometry_review",{}).get("unresolved")
        display = deepcopy(doc)
        if restricted:
            display["boundaries"] = {"initial_K":273.15,"ambient_K":273.15,"film_W_m2K":0.}
        super().load_doc(display,path)
        self.compilation = None
        self.backend_choice.set(doc.get("backend","AUTO"))
        if hasattr(self,"backend_selector"):
            self.backend_selector.configure(state="disabled" if "archive" in doc else "readonly")
        if restricted:
            self.doc["boundaries"] = deepcopy(doc["boundaries"])
            for key in ("initial","ambient","film","fixture","radius"):
                self.form[key].set("")
                self.form_widgets[key].configure(state="disabled")
                self.initial_form[key] = ""
            self.project_note.set("实际机器人路径 · 待补物理输入 · 几何和单位功率投影")
            self.material_info.set("材料区域身份已定义 · 物性待录入")
        self.sync_laser_fields()

    def sync_laser_fields(self):
        if "laser_system" in self.doc:
            text = "逐束设置见「编辑激光和打印头」"
            self.form["radius"].set(text)
            self.form_widgets["radius"].configure(state="disabled")
            self.initial_form["radius"] = text

    def select_backend(self):
        require(self.production_path is None and "archive" not in self.doc, "该生产路由已绑定到签名项目")
        self.doc["backend"] = self.backend_choice.get()
        self.compilation = None
        self.status.set(f"当前选择 {self.backend_choice.get()} · 保存后用于离线编译")

    def compile_current(self):
        doc = self.edit_form()
        directory = self.path.parent if self.path else desktop.LIBRARY
        key = (project.identity(doc), directory)
        if self.compilation is None or self.compilation[0] != key:
            self.compilation = (key, model.compile_document(doc,directory))
        return doc, self.compilation[1]

    def validate(self):
        if self.production_path is not None:
            return super().validate()
        doc, compiled = self.compile_current()
        summary = model.plan(doc,compiled)
        self.text(self.project_text,summary)
        self.status.set(f"{summary['nodes']} 节点 · {summary['elements']} 体单元 · {summary['physical_steps']} 增量")
        return summary

    def preview(self):
        if self.production_path or "archive" in self.doc:
            return super().preview()
        doc, compiled = self.compile_current()
        self.render_activity(compiled[0])
        return model.plan(doc,compiled)

    def render_activity(self,process,*,step=None,layer=None):
        # Only the shell and per-cell provenance are needed for the desktop; do
        # not allocate a dense time-by-surface list to draw one view.
        xy = process.mesh.node_xyz_m
        cells, material = [], []
        for i,c in enumerate(process.cells):
            first = int(process.mesh.first_active_step[i])
            if (step is None or first <= step) and (layer is None or layer == c.track.layer):
                cells.append((process.mesh.connectivity[i]+1).tolist())
                material.append({"layer":c.track.layer,"track":c.track.name,"material":c.track.material,
                                 "first_active_increment":first,"axes_in_global_columns":c.rotation.tolist()})
        require(cells,"所选层在该物理步尚无活动单元")
        motions = [{"kind":m.kind,"points_m":m.points_m,"laser_W":m.laser_W,"left_s":str(m.left_s),
                    "right_s":str(m.right_s),"track":{"layer":m.track.layer,"name":m.track.name,
                    "material":m.track.material} if m.track else None} for m in process.motions
                   if layer is None or not m.track or m.track.layer == layer]
        data = {"nodes":xy,"connectivity_1_based":cells,"material_regions":material,"motions":motions}
        axis = visual.draw_path(self.path_chart.fig,data,self.path_color.get())
        z = np.unique(xy[np.unique(np.asarray(cells)-1),2])*1000
        if z[-1]-z[0] < .08*np.max(np.ptp(xy[:,:2],axis=0))*1000:
            axis.set_zticks([z[-1]])
            axis.tick_params(axis="z",pad=1,labelsize=8)
            axis.set_zlabel("")
            axis.text2D(.88,.68,"Z (mm)",transform=axis.transAxes,fontsize=8)
        self.path_chart.canvas.draw()
        rows = []
        for i,motion in enumerate(motions,1):
            track = motion["track"] or {}
            t = "–".join(f"{float(Fraction(motion[f'{k}_s'])):.5g}" for k in ("left","right"))
            rows.append((i,(i,motion["kind"],track.get("layer",""),track.get("name",""),t,f"{motion['laser_W']:.4g}")))
        desktop.replace_rows(self.route_table,rows)
        self.tabs.select(self.pages["path"])
        self.status.set(f"路径与活动域预览 · {len(cells)} 体单元")
        return len(cells)

    def birth_dialog(self):
        _,compiled = self.compile_current()
        p = compiled[0]
        text = simpledialog.askstring("活动域",f"输入 物理步,层号。层号 0 显示全部。有效物理步 0–{len(p.intervals)}",
                                      initialvalue=f"{len(p.intervals)},0",parent=self.root)
        if text:
            step, layer = map(int,text.split(","))
            require(0 <= step <= len(p.intervals) and layer >= 0,"无效的出生步或层号")
            return self.render_activity(p,step=step,layer=layer or None)

    def plan(self):
        if self.production_path:
            return super().plan()
        return self.show_execution(self.validate())

    def estimate(self):
        if self.production_path:
            return super().estimate()
        return self.report_research(self.validate())

    def build(self):
        if self.production_path:
            return self.production_compile_dialog()
        path = self.saved_for_build()
        target = path.parent / f"build_v12_{self.doc['project_id']}_{project.identity(self.doc)[:10].lower()}"
        self.task("正在生成科学输入和离线计划",lambda:cli.compile_action("build",path,output=target),self.show_execution)

    def publish(self):
        if self.production_path:
            return self.report_research(cli.compile_action("publish",self.production_path))
        doc, compiled = self.compile_current()
        require(compiled[1] is not None and compiled[2] == "SMALL_REFERENCE" and "device_provenance" not in doc,
                "当前模型只有离线或几何证据。原生发布适用已验证的模型通道。")
        if "laser_system" in doc:
            path = self.saved_for_build()
            def show(info):
                self.candidate = Path(info["candidate"])
                self.show_execution(info)
            return self.task("编译并校验小型热源验证候选",lambda:cli.compile_action("publish",path),show)
        return super().publish()

    def refresh_status(self):
        if self.candidate and laser_release.follows(self.candidate):
            state = native.status(self.candidate)
            self.run_overview.set(f"{state['engineering']} · POST {state['committed_POST']}")
            self.show_execution(state)
            return state
        return super().refresh_status()

    def run_dialog(self):
        if not self.candidate:
            self.choose_candidate()
        if not self.candidate:
            return
        if not laser_release.follows(self.candidate):
            return super().run_dialog()
        paths = self.request_paths()
        if paths and messagebox.askyesno("原生单次运行","使用独立批准启动小型热源验证？",parent=self.root):
            return self.submit_native(laser_release.run_argv(self.candidate,*paths),self.candidate,paths[-1])

    def production_compile_dialog(self):
        require(self.production_path is not None,"请先打开 BPR 生产项目")
        source = self.production_path
        target = self.target("保存逐步生产编译清单",".json","PRODUCTION_BUILD.json")
        if target:
            self.task("正在校验冻结源并逐步重编译生产 APDL",lambda:production.compile_project(source,target),self.report_research)

    def robot_dialog(self):
        filename = filedialog.askopenfilename(parent=self.root,title="选择实际机械臂原件",filetypes=[("设备文本","*.txt")])
        if filename:
            return self.preview_device(filename)

    def preview_device(self,filename):
        self.robot_path = Path(filename)
        data = robot.inspect(filename)
        figure = self.path_chart.fig
        figure.clear()
        axis = figure.add_subplot(projection="3d")
        groups = {}
        for move in data["moves"]:
            key = (move["tool"],move["frame"],move["layer"])
            groups.setdefault(key,[]).append(np.array(move["points_m"])*1000)
        from mpl_toolkits.mplot3d.art3d import Line3DCollection

        points = []
        for i,(key,curves) in enumerate(groups.items()):
            axis.add_collection3d(Line3DCollection(curves,colors=visual.COLORS[i%len(visual.COLORS)],
                                  linewidths=1.,label=" / ".join(str(k) for k in key)))
            points.extend(curves)
        if points:
            visual.axes_style(axis)
            visual.equal_box(axis,np.concatenate(points))
            axis.legend(fontsize=8)
        axis.set_title("机器人作业坐标 · 名义运动")
        self.path_chart.canvas.draw()
        self.report_research({k:v for k,v in data.items() if k != "moves"})
        self.tabs.select(self.pages["path"])
        return data

    def apply_robot_profile(self):
        require(self.robot_path and "archive" not in self.doc and self.path,"先打开几何模板并预览实际原件")
        template, filename = self.path, self.robot_path
        chosen = filedialog.askopenfilename(parent=self.root,title="选择已审核的运动映射",filetypes=[("映射","*.json")])
        target = self.target("保存真实路径科研项目",".apdl.json","robot_route.apdl.json") if chosen else None
        if target:
            self.task("核对原件、设备门限和逐段工艺映射",lambda:cli.robot_project(filename,template,chosen,target),
                      lambda data:(self.open(data["project"]),self.preview()))

    def scan_dialog(self):
        source = self.production_path or self.saved_for_build()
        name = filedialog.askopenfilename(parent=self.root,title="选择参数工况表",filetypes=[("工况表","*.json")])
        target = self.target("选择新的工况目录名",".json","SCAN.json") if name else None
        if target:
            data = project.load_json(name)
            self.task("正在保存独立科研工况",lambda:research.scan(source,data,target.with_suffix("")),self.report_research)

    def production_compare_dialog(self):
        target = self.target("选择新的三速度对比目录名",".json","BPR_COMPARISON.json")
        if target:
            self.task("正在提取冻结 ROI 和固定材料点热史",
                      lambda:production.compare(["bpr100","bpr150","bpr200"],target.with_suffix(""),probe_mm=[50.,.75,.7]),
                      self.report_research)

    def compare_dialog(self):
        manifest = filedialog.askopenfilename(parent=self.root,title="选择结果来源清单",filetypes=[("比较清单","*.json")])
        target = self.target("选择新的结果比较目录名",".json","RUN_COMPARISON.json") if manifest else None
        if target:
            self.task("正在按真实物理时间读取已提交结果",
                      lambda:research.compare_runs(manifest,target.with_suffix("")),
                      lambda data:self.report_research({"cases":list(data["cases"]),"directory":str(target.with_suffix(""))}))


def launch(path=None):
    desktop.chart_runtime()
    root = tk.Tk()
    app = Workbench(root)
    if path:
        app.open(path)
    root.mainloop()
