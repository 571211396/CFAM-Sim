"""Windows desktop client for the common Workbench project and result APIs."""

from copy import deepcopy
from fractions import Fraction
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import numpy as np

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_platform.paths import PROJECT
from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file

from . import VERSION, native, project, results, visual


from ..portable import WORK
WORKBENCH = WORK/"workbench"
LIBRARY = PROJECT/"workbench"/"projects"
INK = "#172B43"
MUTED = "#485F77"
PANEL = "#FFFFFF"
GROUND = "#EDF3F8"
ACCENT = "#086F74"
FONT = "Microsoft YaHei UI"
DATASETS = {}
LOCATIONS = {"node":"节点", "element":"单元", "gauss8":"Gauss8 积分点"}


def chart_runtime():
    storage.configure_process_storage()
    folder = storage.storage_paths().cache_root/"apdl_workbench_mpl"
    folder.mkdir(exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(folder)
    from matplotlib import rcParams
    rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False,
                     "pdf.fonttype":42,"figure.facecolor":PANEL,"axes.labelcolor":INK})


def style(root):
    root.configure(background=GROUND)
    root.option_add("*Font",(FONT,10))
    theme = ttk.Style(root)
    theme.theme_use("clam")
    theme.configure("TFrame",background=PANEL)
    theme.configure("TLabel",background=PANEL,foreground=INK)
    theme.configure("Sub.TLabel",background=PANEL,foreground=MUTED,font=(FONT,9))
    theme.configure("Section.TLabel",background=PANEL,foreground=INK,font=(FONT,17,"bold"))
    theme.configure("TButton",padding=(10,6),background="#E9F0F6",foreground=INK,borderwidth=0)
    theme.map("TButton",background=[("active","#D9E7F1"),("disabled","#F1F4F8")])
    theme.configure("Primary.TButton",background=ACCENT,foreground="#FFFFFF",padding=(12,7))
    theme.map("Primary.TButton",background=[("active","#075B60"),("disabled","#769D9E")])
    theme.configure("TNotebook",background=GROUND,borderwidth=0)
    theme.configure("TNotebook.Tab",padding=(17,9),background=GROUND,foreground=MUTED,borderwidth=0)
    theme.map("TNotebook.Tab",background=[("selected",PANEL)],foreground=[("selected",ACCENT)])
    theme.configure("Treeview",background=PANEL,fieldbackground=PANEL,foreground=INK,rowheight=28,borderwidth=0)
    theme.configure("Treeview.Heading",foreground=INK,background="#E9F0F6",borderwidth=0,padding=(6,6))
    theme.map("Treeview",background=[("selected","#CDE8EA")],foreground=[("selected",INK)])
    theme.configure("TCheckbutton",background=PANEL,foreground=INK)


class Canvas:
    def __init__(self,parent,*,toolbar=True):
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        from matplotlib.figure import Figure
        self.fig = Figure(figsize=(6.6,4.5),dpi=95)
        self.canvas = FigureCanvasTkAgg(self.fig,master=parent)
        self.canvas.get_tk_widget().pack(fill="both",expand=True)
        if toolbar:
            bar = NavigationToolbar2Tk(self.canvas,parent,pack_toolbar=False)
            bar.configure(background="#F5F8FB")
            bar.pack(fill="x")

    def blank(self,message):
        self.fig.clear()
        ax = self.fig.add_subplot()
        ax.set_axis_off()
        ax.text(.5,.52,message,ha="center",va="center",color=MUTED,fontsize=13,transform=ax.transAxes)
        self.canvas.draw()


def tree(parent, columns, height):
    grid = ttk.Frame(parent)
    grid.pack(fill="both",expand=True)
    tv = ttk.Treeview(grid,columns=tuple(columns),show="headings",height=height,selectmode="browse")
    bar = ttk.Scrollbar(grid,orient="vertical",command=tv.yview)
    tv.configure(yscrollcommand=bar.set)
    for key,(label,width) in columns.items():
        tv.heading(key,text=label)
        tv.column(key,width=width,anchor="w",stretch=True)
    tv.pack(side="left",fill="both",expand=True)
    bar.pack(side="right",fill="y")
    return tv


def replace_rows(widget, rows):
    widget.delete(*widget.get_children())
    for key,values in rows:
        widget.insert("","end",iid=str(key),values=values)


def edit_json(root,title,data):
    pixels = tk.Toplevel(root)
    pixels.title(title)
    pixels.geometry("850x630")
    panel = ttk.Frame(pixels,padding=16)
    panel.pack(fill="both",expand=True)
    area = tk.Text(panel,font=("Consolas",10),wrap="none",undo=True,foreground=INK,borderwidth=1)
    area.pack(fill="both",expand=True,pady=(0,10))
    area.insert("1.0",project.encoded(data).decode("utf-8"))
    answer = []
    def apply():
        try:
            answer.append(json.loads(area.get("1.0","end")))
        except ValueError as error:
            messagebox.showerror(title,str(error),parent=pixels)
            return
        pixels.destroy()
    ttk.Button(panel,text="应用",style="Primary.TButton",command=apply).pack(side="right")
    pixels.transient(root)
    pixels.grab_set()
    area.focus_set()
    root.wait_window(pixels)
    return answer[0] if answer else None


class Workbench:
    def __init__(self,root):
        self.root = root
        root.title(f"APDL 科研工作台 {VERSION}")
        width,height = min(root.winfo_screenwidth()-56,1440),min(root.winfo_screenheight()-105,900)
        root.geometry(f"{max(1020,width)}x{max(645,height)}+22+30")
        root.minsize(1000,620)
        style(root)
        self.doc = None
        self.path = self.candidate = self.compiled = self.dataset = self.frame = None
        self.queue = Queue()
        self.busy = False
        self.livesolver = None
        self.playing = False
        self.status = tk.StringVar(value="就绪")
        self.title = tk.StringVar(value="选择项目或打开演示")
        header = tk.Frame(root,bg=INK,padx=22,pady=13)
        header.pack(fill="x")
        tk.Label(header,text="CFAM-Sim",bg=INK,fg="#FFFFFF",font=(FONT,20,"bold")).pack(side="left")
        tk.Label(header,text="V1.0",bg=INK,fg="#B9D7E3",font=(FONT,10)).pack(side="left",padx=(11,0),pady=(7,0))
        tk.Label(header,textvariable=self.title,bg=INK,fg="#E8F0F7",font=(FONT,11)).pack(side="right")
        commands = ttk.Frame(root,padding=(17,9))
        commands.pack(fill="x")
        for text,command in (("新建项目",self.new_dialog),("打开",self.open_dialog),("保存",self.save_dialog),
                              ("另存副本",self.copy_dialog),("查看版本",self.version_dialog),("单道双激光示例",lambda:self.open(PROJECT/"examples/single_track.apdl.json")),
                              ("热–固化示例",lambda:self.open(PROJECT/"examples/coupled.apdl.json"))):
            self.button(commands,text,command,primary=text=="新建项目")
        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill="both",expand=True,padx=12,pady=(7,0))
        self.tabs.bind("<<NotebookTabChanged>>",self.tab_changed)
        self.pages = {k:ttk.Frame(self.tabs,padding=16) for k in ("project","materials","path","execution","results")}
        for page,label in zip(self.pages.values(),("项目配置","材料库","打印路径","求解管理","结果分析"),strict=True):
            self.tabs.add(page,text=label)
        self.project_page()
        self.material_page()
        self.path_page()
        self.execution_page()
        self.results_page()
        ttk.Label(root,textvariable=self.status,anchor="w",padding=(16,6),style="Sub.TLabel").pack(fill="x",pady=(6,0))
        self.open(LIBRARY/"synthetic_template.apdl.json")
        self.tick()
        root.protocol("WM_DELETE_WINDOW",self.close)

    def button(self,parent,name,command,primary=False):
        widget=ttk.Button(parent,text=name,command=lambda:self.safe(command),style="Primary.TButton" if primary else "TButton")
        widget.pack(side="left",padx=(0,7),pady=2)
        return widget

    def combo(self,parent,variable,values,callback,width=20):
        box = ttk.Combobox(parent,textvariable=variable,values=values,state="readonly",width=width)
        box.pack(side="left",padx=(0,8),pady=3)
        box.bind("<<ComboboxSelected>>",lambda _:self.safe(callback))
        return box

    def safe(self,callback):
        try:
            return callback()
        except (OSError,ValueError,KeyError,TypeError,RuntimeError) as error:
            self.status.set(f"{type(error).__name__} · {error}")
            messagebox.showerror("APDL 科研工作台",str(error),parent=self.root)
            return None

    def section(self,page,title,subtitle):
        ttk.Label(page,text=title,style="Section.TLabel").pack(anchor="w")
        ttk.Label(page,text=subtitle,style="Sub.TLabel").pack(anchor="w",pady=(4,10))

    def project_page(self):
        page = self.pages["project"]
        self.section(page,"项目配置","文件采用 SI。编辑区可直接输入 mm、℃ 和秒，求解范围由路径和材料占据决定。")
        self.project_note = tk.StringVar()
        ttk.Label(page,textvariable=self.project_note,style="Sub.TLabel",wraplength=1050).pack(anchor="w",pady=(0,12))
        form = ttk.Frame(page)
        form.pack(fill="x",anchor="nw")
        form.columnconfigure(1,weight=1)
        form.columnconfigure(3,weight=1)
        settings = (("title","项目名称"),("mode","物理模式"),("size","长,宽,高 (mm)"),("div","X,Y 网格数"),
                    ("layers","各层厚度 (mm)"),("dt","最大增量 (s)"),("initial","初始温度 (℃)"),("ambient","环境温度 (℃)"),
                    ("film","对流系数 (W/m²·K)"),("radius","高斯半径 (mm)"),("fixture","结构夹持类型"),("class","用途"))
        self.form = {key:tk.StringVar() for key,_ in settings}
        self.form_widgets = {}
        for i,(key,label) in enumerate(settings):
            column = 2*(i%2)
            row = i//2
            ttk.Label(form,text=label).grid(row=row,column=column,sticky="w",padx=(0,11),pady=6)
            if key in {"mode","class"}:
                values = tuple(project.MODES) if key=="mode" else ("validation","calibration","prediction")
                control = ttk.Combobox(form,textvariable=self.form[key],values=values,state="readonly")
                control.bind("<<ComboboxSelected>>",lambda _:self.mode_changed())
            else:
                control = ttk.Entry(form,textvariable=self.form[key])
            control.grid(row=row,column=column+1,sticky="ew",padx=(0,20),pady=6)
            self.form_widgets[key] = control
        self.mode_info = tk.StringVar()
        ttk.Label(page,textvariable=self.mode_info,style="Sub.TLabel",wraplength=1000).pack(anchor="w",pady=(9,5))
        row = ttk.Frame(page)
        row.pack(fill="x",pady=(10,0))
        self.button(row,"校验项目",self.validate,True)
        self.button(row,"高级项目参数",self.project_json)
        self.button(row,"导出当前材料和工艺配置",self.export_project)
        self.button(row,"建立顺序热阶段",self.thermal_stage)
        self.project_text = tk.Text(page,height=8,bg="#F5F8FC",fg=INK,relief="flat",padx=10,pady=8,wrap="word")
        self.project_text.pack(expand=True,fill="both",pady=(15,0))
        self.project_text.configure(state="disabled")

    def material_page(self):
        page = self.pages["materials"]
        self.section(page,"材料库","双击参数行编辑数值。密度、导热、固化及力学记录共用同一张有来源的材料卡。")
        bar = ttk.Frame(page)
        bar.pack(fill="x",pady=(0,8))
        self.material_pick = tk.StringVar()
        self.material_box = self.combo(bar,self.material_pick,(),self.material_fields,width=31)
        for label,action in (("新建材料卡",self.add_material),("编辑整卡",self.card_json),("导入 SI 材料卡",self.import_material),("导出材料卡",self.export_material)):
            self.button(bar,label,action)
        self.material_info = tk.StringVar()
        ttk.Label(page,textvariable=self.material_info,wraplength=1070,style="Sub.TLabel").pack(anchor="w",pady=(0,10))
        self.material_table = tree(page,{"property":("参数",285),"value":("数值或记录",300),"unit":("界面单位",120),"source":("材料证据",260)},15)
        self.material_table.bind("<Double-1>",lambda _:self.safe(self.edit_material_value))

    def path_page(self):
        page = self.pages["path"]
        self.section(page,"打印路径与材料出生","实线为沉积，虚线为非沉积移动。网格颜色可跟踪材料、打印道、层和首次活动步。")
        buttons = ttk.Frame(page)
        buttons.pack(fill="x")
        self.path_color=tk.StringVar(value="material")
        self.combo(buttons,self.path_color,("material","track","layer","birth"),self.preview,width=11)
        self.button(buttons,"编译与预览",self.preview,True)
        self.button(buttons,"编辑路径事件",self.edit_route)
        self.button(buttons,"导入 CSV / TXT",self.import_route)
        self.button(buttons,"导入 G-code",self.import_gcode)
        side = ttk.Panedwindow(page,orient="horizontal")
        side.pack(fill="both",expand=True,pady=(10,0))
        chart,detail = ttk.Frame(side),ttk.Frame(side,padding=(9,2))
        side.add(chart,weight=3)
        side.add(detail,weight=2)
        self.path_chart = Canvas(chart)
        self.path_chart.blank("载入路径后可预览结构化网格")
        self.route_table = tree(detail,{"id":("序号",52),"kind":("工艺",82),"layer":("层",35),"track":("打印道",96),
                                       "t":("时段 (s)",125),"power":("有效 W",72)},13)

    def execution_page(self):
        page = self.pages["execution"]
        self.section(page,"求解管理","模型发布与正式启动分开。运行使用真实批准凭据、发布 SHA 和现有单次占用机制。")
        bar = ttk.Frame(page)
        bar.pack(fill="x")
        for label,action in (("生成模型",self.build),("求解计划",self.plan),("发布候选",self.publish),
                             ("选择候选",self.choose_candidate),("正式运行",self.run_dialog),("刷新状态",self.refresh_status),
                             ("恢复检查点",self.resume_dialog),("打开原生结果",self.open_native_dialog)):
            self.button(bar,label,action,label=="发布候选")
        self.button(bar,"结构状态编译",self.structure_input)
        self.run_overview=tk.StringVar(value="待发布")
        ttk.Label(page,textvariable=self.run_overview,wraplength=1100,style="Sub.TLabel").pack(fill="x",pady=(13,9))
        self.run_text = tk.Text(page,bg="#F5F8FC",fg=INK,font=("Consolas",10),relief="flat",padx=12,pady=10,wrap="word")
        self.run_text.pack(expand=True,fill="both")
        self.run_text.configure(state="disabled")

    def results_page(self):
        page = self.pages["results"]
        self.section(page,"结果分析","节点、单元和积分点结果保留各自来源。按事件、材料及参考坐标查询和导出。")
        row = ttk.Frame(page)
        row.pack(fill="x")
        self.data_pick,self.field_pick,self.region = (tk.StringVar() for _ in range(3))
        self.data_box=self.combo(row,self.data_pick,(),self.select_dataset,31)
        self.field_box=self.combo(row,self.field_pick,(),self.draw_current,23)
        self.region_box=self.combo(row,self.region,(),self.draw_current,11)
        self.frame_index = tk.StringVar(value="1")
        self.spin = ttk.Spinbox(row,from_=1,to=1,textvariable=self.frame_index,width=7,command=lambda:self.safe(self.show_frame))
        self.spin.pack(side="left",padx=(0,8))
        self.spin.bind("<Return>",lambda _:self.safe(self.show_frame))
        self.button(row,"定位事件",self.show_frame)
        self.button(row,"播放 / 暂停",self.animate)
        row = ttk.Frame(page)
        row.pack(fill="x")
        self.show_mesh = tk.BooleanVar(value=True)
        self.deform = tk.StringVar(value="0")
        self.slice_axis = tk.StringVar(value="外表面")
        self.slice_mm = tk.StringVar(value="0")
        self.clim = tk.StringVar()
        ttk.Checkbutton(row,text="网格",variable=self.show_mesh,command=lambda:self.safe(self.draw_current)).pack(side="left",padx=(0,12))
        for label,var,width in (("变形倍率",self.deform,5),("色标范围",self.clim,12)):
            ttk.Label(row,text=label).pack(side="left")
            field = ttk.Entry(row,textvariable=var,width=width)
            field.pack(side="left",padx=(6,10))
            field.bind("<Return>",lambda _:self.safe(self.draw_current))
        self.combo(row,self.slice_axis,("外表面","X","Y","Z"),self.select_slice,7)
        cut = ttk.Entry(row,textvariable=self.slice_mm,width=8)
        cut.pack(side="left",padx=(0,4))
        cut.bind("<Return>",lambda _:self.safe(self.draw_current))
        ttk.Label(row,text="mm").pack(side="left",padx=(0,12))
        self.button(row,"重绘",self.draw_current)
        self.button(row,"历程 / 对比",self.plot_history)
        self.button(row,"导出",self.export_dialog)
        panel=ttk.Panedwindow(page,orient="horizontal")
        panel.pack(fill="both",expand=True,pady=(7,0))
        view,detail=ttk.Frame(panel),ttk.Frame(panel,padding=(12,6))
        panel.add(view,weight=5)
        panel.add(detail,weight=2)
        self.result_chart=Canvas(view)
        self.result_chart.blank("打开已封存演示或原生结果")
        ttk.Label(detail,text="事件与来源",style="Section.TLabel").pack(anchor="w")
        self.event_label=tk.StringVar()
        ttk.Label(detail,textvariable=self.event_label,wraplength=280,justify="left").pack(fill="x",pady=(6,12))
        ttk.Label(detail,text="固定位置查询  XYZ (mm)").pack(anchor="w")
        self.probe_xyz=tk.StringVar(value="0,0,0")
        ttk.Entry(detail,textvariable=self.probe_xyz).pack(fill="x",pady=5)
        row=ttk.Frame(detail)
        row.pack(fill="x")
        self.button(row,"查询",self.probe)
        self.button(row,"导出探针历程",self.export_probe)
        self.probe_label=tk.StringVar()
        ttk.Label(detail,textvariable=self.probe_label,wraplength=285,justify="left").pack(fill="x",pady=(8,3))
        ttk.Label(detail,text="色标留空时随当前结果。输入最小值,最大值可固定，使用色标显示单位。",style="Sub.TLabel",
                  wraplength=280).pack(anchor="w",pady=(8,0))

    def text(self,widget,value):
        widget.configure(state="normal")
        widget.delete("1.0","end")
        widget.insert("1.0",value if isinstance(value,str) else project.encoded(value).decode("utf-8"))
        widget.configure(state="disabled")

    def task(self,label,run,done):
        require(not self.busy,"目前有一项后台操作，请等待完成")
        self.busy=True
        self.status.set(label)
        def work():
            try:
                self.queue.put((done,run(),None))
            except Exception as error:
                self.queue.put((None,None,error))
        Thread(target=work,daemon=True).start()

    def tick(self):
        try:
            done,value,error = self.queue.get_nowait()
        except Empty:
            pass
        else:
            self.busy=False
            if error:
                self.status.set(str(error))
                messagebox.showerror("后台操作",str(error),parent=self.root)
            else:
                self.safe(lambda:done(value))
        self.root.after(150,self.tick)

    def close(self):
        if self.livesolver is not None and self.livesolver.poll() is None:
            self.status.set("原生运行由正式控制器管理，关闭界面会保留其进程及证据。")
        self.release_dataset()
        self.root.destroy()

    def load_doc(self,doc,path=None):
        self.release_dataset()
        self.doc,self.path = deepcopy(doc),Path(path) if path else None
        self.candidate,self.compiled = None,None
        self.path_chart.blank("选择编译与预览")
        self.result_chart.blank("选择一套已保存的结果")
        self.event_label.set("")
        self.run_overview.set("待发布")
        self.title.set(doc["title"])
        archive = doc.get("archive")
        purpose = doc["case_class"]
        self.form["class"].set(purpose)
        self.form["title"].set(doc["title"])
        self.form["mode"].set(doc["mode"])
        self.project_note.set(archive["note"] if archive else f"{doc['project_id']}  ·  工作目录 {self.path.parent if self.path else WORKBENCH/'user_projects'}")
        for key,w in self.form_widgets.items():
            w.configure(state="disabled" if archive else "readonly" if key in {"mode","class"} else "normal")
        if not archive:
            geo,b = doc["geometry"],doc["boundaries"]
            fmt = lambda values: ", ".join(f"{v:.9g}" for v in values)
            if "axes_m" not in geo:
                self.form["size"].set(fmt(np.asarray(geo["dimensions_m"])*1000))
                self.form["div"].set(fmt(geo["xy_divisions"]))
                self.form["layers"].set(fmt(np.asarray(geo["layer_thickness_m"])*1000))
            else:
                for key in ("size","div","layers"):
                    self.form[key].set("自定义坐标轴")
                    self.form_widgets[key].configure(state="disabled")
            for key,value in (("dt",doc["solver"]["max_step_s"]),("initial",f"{b['initial_K']-273.15:.9g}"),
                              ("ambient",f"{b['ambient_K']-273.15:.9g}"),("film",b["film_W_m2K"]),
                              ("radius",doc["laser"]["radius_m"]*1000),("fixture",b.get("fixture", {}).get("type",""))):
                self.form[key].set(value)
        else:
            for key in set(self.form)-{"title","mode","class"}:
                self.form[key].set("")
        self.initial_form = {k:v.get() for k,v in self.form.items()}
        keys = archive["datasets"] if archive else []
        self.data_box.configure(values=tuple(DATASETS[k] for k in keys))
        self.data_pick.set(DATASETS[keys[0]] if keys else "")
        self.populate_cards()
        self.mode_changed()
        self.text(self.project_text,archive if archive else {"输入单位":"SI (m, kg, s, K, Pa, W, J)","用户路径":str(self.path or "新建项目"),"资源":doc.get("resources",{})})
        self.status.set("项目已载入" if path else "项目已建立，保存后可编译")

    def edit_form(self):
        doc = self.doc
        require("archive" not in doc,"该项目关联已封存科学数据。新建可编辑项目进行新的求解")
        values = {k:v.get() for k,v in self.form.items()}
        for field in ("title","mode"):
            doc[field] = values[field]
        doc["case_class"] = values["class"]
        numeric = lambda key,conv: [conv(p.strip()) for p in values[key].split(",")]
        if "axes_m" not in doc["geometry"]:
            for field,key,converter in (("size","dimensions_m",lambda s:project.si(s,"mm")),("div","xy_divisions",int),
                                        ("layers","layer_thickness_m",lambda s:project.si(s,"mm"))):
                if self.initial_form[field] != values[field]:
                    doc["geometry"][key] = numeric(field,converter)
        for field,key in (("initial","initial_K"),("ambient","ambient_K"),("film","film_W_m2K")):
            if self.initial_form[field] != values[field]:
                doc["boundaries"][key] = float(values[field]) if field=="film" else project.si(values[field],"C")
        if self.initial_form["radius"] != values["radius"]:
            doc["laser"]["radius_m"] = project.si(values["radius"],"mm")
        if self.initial_form["dt"] != values["dt"]:
            doc["solver"]["max_step_s"] = values["dt"]
        if self.initial_form["fixture"] != values["fixture"]:
            doc["boundaries"].setdefault("fixture",{})["type"] = values["fixture"]
        self.initial_form = values
        self.title.set(doc["title"])
        return doc

    def mode_changed(self):
        mode = self.form["mode"].get()
        capability = {
            "STEADY_THERMAL":"稳态已封存基准可审阅。V1.0 通用原生发布使用瞬态热通道。",
            "THERMAL_STRESS":"顺序结构阶段需要已验收热史与独立结构发布。通用工作台提供结构结果回读。",
            "THERMAL_CURE_RESIDUAL":"顺序结构阶段需要已原生提交的热–固化史。双材料演示包含 92 个结构事件。",
        }
        self.mode_info.set(project.MODES.get(mode,mode)+"  ·  "+capability.get(mode,"使用变步长热通道、正式 POST 及独立 DPF 核查。"))

    def open(self,path):
        self.load_doc(project.read_project(path),path)
        self.tabs.select(self.pages["project"])

    def open_dialog(self):
        path=filedialog.askopenfilename(parent=self.root,initialdir=WORKBENCH,filetypes=[("Workbench 项目","*.apdl.json"),("JSON","*.json")])
        if path:
            self.open(path)

    def new_project(self,identifier,title=None):
        self.load_doc(project.make_project(identifier,title))
        self.tabs.select(self.pages["project"])

    def new_dialog(self):
        identifier=simpledialog.askstring("新建项目","项目 ID（ASCII 小写，可含数字和下划线）",parent=self.root)
        if identifier:
            self.new_project(identifier)

    def choose_save(self,extension,name,types):
        directory = WORKBENCH/"user_projects"
        directory.mkdir(exist_ok=True)
        return filedialog.asksaveasfilename(parent=self.root,initialdir=directory,defaultextension=extension,
                                            initialfile=name,filetypes=types)

    def save(self,path):
        self.path=project.save_project(path,self.edit_form())
        self.status.set(f"已保存 {self.path.name}")
        return self.path

    def save_dialog(self):
        require("archive" not in self.doc,"演示项目引用冻结结果，请新建项目或导出当前配置")
        if self.path and not self.path.is_relative_to(LIBRARY) and not self.path.is_relative_to(PROJECT/"examples"):
            return self.save(self.path)
        path=self.choose_save(".apdl.json",self.doc["project_id"]+".apdl.json",[("Workbench 项目","*.apdl.json")])
        return self.save(path) if path else None

    def copy_dialog(self):
        identifier=simpledialog.askstring("另存副本","新项目 ID",parent=self.root)
        if identifier:
            doc = self.edit_form() if "archive" not in self.doc else self.doc
            copy = project.copy_project(doc,identifier)
            path = self.choose_save(".apdl.json",identifier+".apdl.json",[("Workbench 项目","*.apdl.json")])
            if path:
                self.open(project.save_project(path,copy))

    def version_dialog(self):
        require(self.path is not None,"先保存项目")
        revisions = self.path.parent/(self.path.name+".versions")
        path=filedialog.askopenfilename(parent=self.root,initialdir=revisions if revisions.exists() else self.path.parent,
                                        filetypes=[("项目版本","*.json")],title="以只读预览查看历史版本")
        if path:
            edit_json(self.root,"历史版本预览",project.read_project(path))

    def project_json(self):
        new = edit_json(self.root,"高级 SI 项目配置",self.edit_form())
        if new is not None:
            require(new["schema"] == project.SCHEMA and new["units"] == "SI","保持项目 schema 和 SI 声明")
            self.load_doc(new,self.path)

    def export_project(self):
        path=self.choose_save(".json",self.doc["project_id"]+"_configuration.json",[("JSON","*.json")])
        if path:
            values = self.doc if "archive" in self.doc else self.edit_form()
            if "archive" in values:
                values = deepcopy(values)
                values["archive_sources"] = self.archive_materials()
            project.write_exclusive(project.output_directory(path),values)

    def thermal_stage(self):
        from .stages import thermal_stage
        source=self.saved_for_build()
        path=self.choose_save(".apdl.json",source.stem+"_heat.apdl.json",[("Workbench 项目","*.apdl.json")])
        if path:
            self.open(thermal_stage(source,path))

    def archive_materials(self):
        if self.doc["project_id"] == "demo_bpr" or self.doc.get("archive",{}).get("entire_history_steps") == 7504:
            import tomllib
            results.verified_sha(results.BPR,results.BPR_SHA)
            entry = project.load_json(results.BPR)["cases"]["bpr150"]
            card = tomllib.loads(results.read_pin(entry["thermal_material"]).read_text("utf-8"))
            case = tomllib.loads(results.read_pin(entry["case"]).read_text("utf-8"))
            return [{"id":1,"name":"legacy 冻结热材料","source":entry["thermal_material"]["path"],"evidence":entry["thermal_material"],
                     "classification":"冻结标定工况", "thermal":card,"process":case}]
        archive = results.phase6_process()
        return [{"id":int(k),"name":f"合成材料 {k}","source":str(results.PROCESS_INPUT),
                 "classification":"SYNTHETIC_BENCHMARK","properties":v} for k,v in archive["synthetic_materials"].items()]

    def populate_cards(self):
        self.cards = self.archive_materials() if "archive" in self.doc else self.doc["materials"]
        labels = [f"{r['id']}  ·  {r.get('name',r.get('file','引用卡'))}" for r in self.cards]
        self.material_box.configure(values=labels)
        self.material_pick.set(labels[0] if labels else "")
        self.material_fields()

    def material_fields(self):
        if not self.material_pick.get():
            return
        index = int(self.material_pick.get().split("  ·  ",1)[0])
        card = next(c for c in self.cards if c["id"]==index)
        self.active_card=card
        self.material_info.set(f"{card.get('classification','外部引用')}  ·  {card.get('source',card.get('file',''))}")
        rows=[]
        self.material_keys={}
        def flatten(value,prefix=()):
            for key,item in value.items():
                path = (*prefix,key)
                if isinstance(item,dict) and item:
                    flatten(item,path)
                elif len(prefix)>0:
                    iid=str(len(rows))
                    self.material_keys[iid]=path
                    scale,unit = self.material_display(key)
                    shown = item
                    if scale and isinstance(item,list) and all(isinstance(v,(int,float)) for v in item):
                        shown=[v/scale for v in item]
                    elif scale and isinstance(item,(float,int)):
                        shown=item/scale
                    rows.append((iid,(" / ".join(path),json.dumps(shown,ensure_ascii=False,default=str),unit,card.get("classification","引用"))))
        flatten(card)
        replace_rows(self.material_table,rows)

    @staticmethod
    def material_display(key):
        if key in {"E_Pa","G_Pa"}:
            return 1e9,"GPa"
        suffixes = {"_kg_m3":"kg/m³","_J_kgK":"J/(kg·K)","_W_mK":"W/(m·K)","_J_kg":"J/kg",
                    "_J_mol":"J/mol","_s_inv":"1/s","_K":"K","_per_K":"1/K"}
        return None,next((v for k,v in suffixes.items() if key.endswith(k)),"")

    def edit_material_value(self):
        self.edit_form()
        selected=self.material_table.selection()
        if not selected:
            return
        item=self.material_table.item(selected[0])["values"]
        name=self.material_keys[selected[0]]
        raw=simpledialog.askstring("编辑材料参数",f"{item[0]}  {item[2]}",initialvalue=str(item[1]),parent=self.root)
        if raw is None:
            return
        value=json.loads(raw)
        scale,_=self.material_display(name[-1])
        if scale:
            value=[v*scale for v in value] if isinstance(value,list) else value*scale
        obj=self.active_card
        for key in name[:-1]:
            obj=obj[key]
        obj[name[-1]]=value
        self.material_fields()
        self.status.set("材料已编辑，保存后参与新发布")

    def add_material(self):
        doc=self.edit_form()
        mid=max((r["id"] for r in doc["materials"]),default=0)+1
        card=edit_json(self.root,"新建独立材料卡",{"id":mid,"name":f"Material {mid}","classification":"SYNTHETIC_BENCHMARK",
              "source":"", "thermal":{"density_kg_m3":None,"heat_capacity_J_kgK":None,"conductivity_W_mK":None,"birth_K":None},
              "cure":{"reactive":False},"mechanical":{}})
        if card:
            require(card["id"] not in {r["id"] for r in doc["materials"]},"材料编号已存在")
            doc["materials"].append(card)
            self.populate_cards()

    def card_json(self):
        if "archive" in self.doc:
            edit_json(self.root,"归档材料卡预览",self.active_card)
            return
        self.edit_form()
        card=edit_json(self.root,"材料卡 · SI 与证据来源",self.active_card)
        if card:
            require(card["id"] == self.active_card["id"],"已分配的材料编号不可在这里更改")
            self.active_card.clear()
            self.active_card.update(card)
            self.populate_cards()

    def import_material(self):
        doc=self.edit_form()
        filename=filedialog.askopenfilename(parent=self.root,initialdir=WORKBENCH,filetypes=[("SI 材料卡","*.json")])
        if filename:
            path=Path(filename).resolve(strict=True)
            card=project.load_json(path)
            require(card.get("units") == "SI" and path.drive.upper() == __import__("ansys_simulation_agent.portable",fromlist=["DRIVE"]).DRIVE,"导入要求 工作区所在卷上的 SI 材料卡")
            mid=max((r["id"] for r in doc["materials"]),default=0)+1
            doc["materials"].append({"id":mid,"file":str(path),"sha256":sha_file(path)})
            self.populate_cards()

    def export_material(self):
        path=self.choose_save(".json",f"material_{self.active_card['id']}.json",[("JSON","*.json")])
        if path:
            clone=self.active_card
            if "file" in clone:
                p=Path(clone["file"])
                results.verified_sha(p,clone["sha256"])
                clone=project.load_json(p) | {"id":clone["id"]}
            project.write_exclusive(project.output_directory(path),clone|{"units":"SI"})

    def edit_route(self):
        doc=self.edit_form()
        raw=edit_json(self.root,"路径、初始材料和搭接 · SI",{k:doc[k] for k in ("path","existing","overlap_policy")})
        if raw:
            for key in ("path","existing","overlap_policy"):
                doc[key]=raw[key]
            self.compiled=None

    def import_route(self):
        doc=self.edit_form()
        filename=filedialog.askopenfilename(parent=self.root,initialdir=WORKBENCH,filetypes=[("CSV / TXT 路径","*.csv *.txt *.tsv")])
        if filename:
            options=edit_json(self.root,"路径单位、全局坐标及起点",{"length_unit":"mm","speed_unit":"mm/min","coordinates":"absolute","start_m":[0.,0.,0.]})
            if options:
                self.load_route_file(filename,options)

    def load_route_file(self,filename,options):
        doc=self.edit_form()
        p=Path(filename).resolve(strict=True)
        rows=project.import_points(p.read_text("utf-8-sig"),delimiter="," if p.suffix.lower()==".csv" else "\t",**options)
        doc["path"]={"format":"events_si","events":rows,"import_source":str(p),"import_sha256":sha_file(p),"conversion":options}
        self.status.set(f"已导入 {len(rows)} 个工艺事件")
        return rows

    def import_gcode(self):
        doc=self.edit_form()
        filename=filedialog.askopenfilename(parent=self.root,initialdir=WORKBENCH,filetypes=[("受限 G-code","*.gcode *.nc *.gco")])
        if filename:
            path=Path(filename)
            options=edit_json(self.root,"G-code 沉积行、道及材料映射",{"format":"gcode","text":path.read_text("utf-8-sig"),
                "deposition_lines":[],"tools":{"0":1},"chord_error_m":1e-5,"power_W_per_unit":1.,"source_sha256":sha_file(path)})
            if options:
                doc["path"]=options

    def model(self):
        doc=self.edit_form()
        directory=self.path.parent if self.path else WORKBENCH/"user_projects"
        return native.WorkbenchModel(doc,directory)

    def validate(self):
        result=native.summary(self.model())
        self.text(self.project_text,result)
        self.status.set(f"配置通过 · {result['nodes']} 节点 / {result['solid_elements']} 体单元 / {result['physical_steps']} 步")
        return result

    def preview(self):
        if "archive" in self.doc:
            keys=self.doc["archive"]["datasets"]
            if "phase6_thermal" not in keys:
                return self.preview_bpr(keys)
            input_data=results.phase6_process()
        else:
            self.compiled=self.model()
            input_data=self.compiled.inputs()
        visual.draw_path(self.path_chart.fig,input_data,self.path_color.get())
        self.path_chart.canvas.draw()
        structure=input_data.get("process",input_data)
        rows=[]
        for i,m in enumerate(structure["motions"],1):
            row=m["track"] or {}
            t="–".join(f"{float(Fraction(m[f'{k}_s'])):.5g}" for k in ("left","right"))
            rows.append((i,(i,m["kind"],row.get("layer",""),row.get("name",""),t,f"{m['laser_W']:.4g}")))
        replace_rows(self.route_table,rows)
        self.tabs.select(self.pages["path"])
        self.status.set(f"路径预览 · {len(rows)} 工艺事件")
        return input_data

    def preview_bpr(self,keys):
        existing=self.dataset if self.dataset is not None and self.dataset.key in keys else None
        dataset=existing or results.open_dataset(keys[0])
        try:
            step=(self.frame.index+1) if existing and self.frame else dataset.count//2
            frame,spots=visual.draw_bpr_sources(self.path_chart.fig,dataset,step)
            self.path_chart.canvas.draw()
        finally:
            if existing is None:
                dataset.close()
        rows=[(i,(i,"有效高斯热源","",tag,f"{float(Fraction(frame.time)):.5g}",f"{watts:.8g}"))
              for i,(tag,_,_,_,watts) in enumerate(spots,1)]
        replace_rows(self.route_table,rows)
        self.tabs.select(self.pages["path"])
        self.status.set("冻结 BPR · 当前已沉积几何及双束表面投影")
        return {"step":step,"time_s":frame.time,"source":frame.source,"laser_spots":spots}

    def saved_for_build(self):
        require(self.path is not None and not self.path.is_relative_to(LIBRARY) and not self.path.is_relative_to(PROJECT/"examples"),"请先用“保存”将项目保存到 workbench/user_projects，再生成模型或发布候选")
        return self.save(self.path)

    def show_execution(self,data):
        self.tabs.select(self.pages["execution"])
        self.text(self.run_text,data)
        self.status.set("已取得当前操作结果")

    def build(self):
        source=self.saved_for_build()
        suffix=project.identity(project.read_project(source))[:10].lower()
        target=source.parent/f"build_{self.doc['project_id']}_{suffix}"
        require(not target.exists(),f"此版本已有构建产物 {target}，可直接发布")
        if self.doc["mode"]=="STEADY_THERMAL":
            from .stages import steady_build
            self.task("正在静态组装稳态模型及独立热平衡",lambda:steady_build(source,target),self.show_execution)
        else:
            self.task("正在生成 APDL 和独立参考",lambda:native.build(source,target),lambda p:self.show_execution({"build":str(p)}))

    def plan(self):
        source=self.saved_for_build()
        self.task("正在核对工艺时钟、预算和独立参考",lambda:native.plan(source),self.show_execution)

    def publish(self):
        source=self.saved_for_build()
        suffix=project.identity(project.read_project(source))[:10].lower()
        build=source.parent/f"build_{self.doc['project_id']}_{suffix}"
        def complete(root):
            self.candidate=root
            self.show_execution(project.load_json(root/"SINGLE_RUN_REQUEST.json"))
            self.run_overview.set(str(root))
        self.task("正在发布带 SHA 的单次候选",lambda:native.publish(source,build_dir=build if build.is_dir() else None),complete)

    def choose_candidate(self):
        path=filedialog.askdirectory(parent=self.root,initialdir=native.smp.CANDIDATES,title="选择已有签名候选")
        if path:
            candidate=Path(path)
            if candidate.name.startswith("wb_"):
                native.verify(candidate)
            self.candidate=candidate
            self.show_execution(project.load_json(candidate/"SINGLE_RUN_REQUEST.json"))

    def refresh_status(self):
        require(self.candidate is not None,"先选择已发布候选")
        state=native.status(self.candidate)
        self.run_overview.set(f"求解 {state['native_completion']}   ·   科学 {state['science']}   ·   执行 {state['engineering']}")
        self.show_execution(state)
        return state

    def request_paths(self):
        require(self.candidate is not None,"先选择已发布候选")
        paths=filedialog.askopenfilename(parent=self.root,initialdir=native.smp.RUNS,title="选择独立正式批准记录",
                                         filetypes=[("批准 JSON","*.json")])
        if not paths:
            return None
        grant=Path(paths)
        digest=simpledialog.askstring("正式批准记录","输入独立批准记录的 SHA-256",parent=self.root)
        if not digest:
            return None
        require(sha_file(grant)==digest.strip().upper(),"正式批准记录 SHA 不匹配")
        default=self.candidate.name+"_run"
        name=simpledialog.askstring("原生运行证据","新运行证据目录名（ASCII）",initialvalue=default,parent=self.root)
        return (grant,digest.strip().upper(),native.smp.RUNS/name) if name else None

    def submit_native(self,argv):
        require(self.livesolver is None or self.livesolver.poll() is not None,"本界面已有原生任务")
        def run():
            self.livesolver=subprocess.Popen(argv,cwd=PROJECT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                encoding="utf-8",creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            output,error=self.livesolver.communicate()
            return {"controller_exit_code":self.livesolver.returncode,"controller_report":output,"controller_stderr":error}
        self.task("正式控制器正在运行。可刷新状态查看提交与资源样本",run,self.show_execution)

    def run_dialog(self):
        if not self.candidate:
            self.choose_candidate()
        paths=self.request_paths()
        if paths and messagebox.askyesno("原生单次运行","按已签名资源与科学门限启动一次 MAPDL？",parent=self.root):
            self.submit_native(native.run_signed(self.candidate,*paths))

    def resume_dialog(self):
        from .cli import resume_plan,resume_argv
        require(self.candidate is not None,"先选择恢复候选或来源运行")
        state=resume_plan(self.candidate)
        self.show_execution(state)
        if state.get("signed_resume") and messagebox.askyesno("现有恢复候选","使用此候选的独立续算授权？",parent=self.root):
            paths=self.request_paths()
            if paths:
                self.submit_native(resume_argv(self.candidate,*paths))

    def open_native_dialog(self):
        require(self.candidate is not None,"先选择对应原生候选")
        path=filedialog.askdirectory(parent=self.root,initialdir=native.smp.RUNS,title="选择原生运行的证据目录")
        if not path:
            return
        digest=simpledialog.askstring("原生证据索引","输入 NATIVE_EVIDENCE_SHA256_INDEX.json 的独立 SHA-256",parent=self.root)
        if digest:
            self.use_dataset(results.NativeDataset(self.candidate,path,digest))

    def structure_input(self):
        from .stages import prepare_structure
        require(isinstance(self.dataset,results.NativeDataset),"先加载拟用于顺序结构计算的已提交原生热结果")
        dataset=self.dataset
        path=self.choose_save(".json","structural_stage.json",[("结构准备目录名","*.json")])
        if path:
            target=Path(path).with_suffix("")
            self.task("正在传递原生热史及材料参考状态",lambda:prepare_structure(dataset,target),self.show_execution)

    def release_dataset(self):
        if self.dataset is not None and hasattr(self.dataset,"close"):
            self.dataset.close()
        self.dataset=self.frame=None
        self.playing=False

    def select_dataset(self):
        selected=self.data_pick.get()
        key=next((k for k,v in DATASETS.items() if v==selected),None)
        if key:
            self.use_dataset(results.open_dataset(key))

    def use_dataset(self,dataset):
        self.release_dataset()
        self.dataset=dataset
        self.data_pick.set(DATASETS.get(dataset.key,dataset.key))
        self.frame_index.set(str(dataset.count))
        self.spin.configure(to=dataset.count)
        self.field_pick.set("")
        self.region.set("全部材料")
        self.deform.set("0")
        self.slice_axis.set("外表面")
        self.clim.set("")
        self.probe_label.set("")
        self.probe_xyz.set("0,0,0")
        self.show_frame()
        self.tabs.select(self.pages["results"])
        self.status.set(f"已载入 {dataset.count} 个可查询事件")

    def tab_changed(self,event):
        if (getattr(self,"pages",None) and self.tabs.select()==str(self.pages["results"])
                and self.dataset is None and self.doc is not None and "archive" in self.doc):
            self.safe(self.select_dataset)

    def show_frame(self):
        require(self.dataset is not None,"先载入归档数据")
        self.frame=self.dataset.frame(int(self.frame_index.get())-1)
        menu=[f"{k}  ·  {f.label}" for k,f in self.frame.fields.items()]
        self.field_box.configure(values=menu)
        if self.field_pick.get() not in menu:
            self.field_pick.set(menu[0])
        self.region_box.configure(values=("全部材料",*map(str,np.unique(self.frame.materials))))
        self.draw_current()
        return self.frame

    def field_selection(self):
        require(self.frame is not None,"先选择结果事件")
        key=self.field_pick.get().split("  ·  ",1)[0]
        return key,int(self.region.get()) if self.region.get().isdigit() else None

    def select_slice(self):
        if self.frame is not None and self.slice_axis.get()!="外表面":
            axis="XYZ".index(self.slice_axis.get())
            nodes,_ = self.frame.selection(self.field_selection()[1])
            self.slice_mm.set(f"{float(np.mean(self.frame.xyz_m[nodes,axis]))*1000:.9g}")
        self.draw_current()

    def draw_current(self):
        name,material=self.field_selection()
        frame=self.frame
        self.probe_label.set("")
        if not frame.selection(material)[1].any():
            self.result_chart.blank("该材料在此事件尚无活动单元")
            self.event_label.set(f"{frame.event}\nt = {float(Fraction(frame.time)):.6g} s\n{frame.source.replace('_',' ')}")
            return None
        section=None if self.slice_axis.get()=="外表面" else ("XYZ".index(self.slice_axis.get()),float(self.slice_mm.get()))
        limits=tuple(map(float,self.clim.get().split(","))) if self.clim.get().strip() else None
        require(limits is None or len(limits)==2,"色标区间输入最小值,最大值")
        previous=self.result_chart.fig.axes[0] if self.result_chart.fig.axes else None
        view=(previous.elev,previous.azim) if previous is not None and hasattr(previous,"elev") else None
        visual.draw_field(self.result_chart.fig,frame,name,material=material,mesh=self.show_mesh.get(),
                          scale=float(self.deform.get()),section=section,limits=limits,view=view)
        self.result_chart.canvas.draw()
        stats=results.extrema(frame,name,material)
        lo,hi=stats["min"],stats["max"]
        extrema=visual.display_scale(np.array([lo["value"],hi["value"]]),stats["unit"])
        fmt=lambda xyz:", ".join(f"{x*1000:.4g}" for x in xyz)
        provenance=self.dataset.metadata
        scientific=provenance.get("scientific_role",provenance.get("science","见原始回执"))
        role=frame.metadata.get("role",frame.event)
        event={"PHYSICAL_ENDPOINT":"物理步端点","BEFORE_RELEASE":"夹持释放前","AFTER_RELEASE":"夹持释放后"}.get(role,role)
        self.event_label.set(f"{event}\nt = {float(Fraction(frame.time)):.6g} s\n{frame.source.replace('_',' ')}\n{str(scientific).replace('_',' ')}\n\n"
            f"{LOCATIONS[frame.fields[name].location]} · {frame.fields[name].coordinates}\n"
            + ("由节点温度及材料导热张量派生\n" if frame.fields[name].origin=="FOURIER_DERIVED_FROM_NODE_TEMP" else "")
            +
            f"最小 {extrema[0][0]:.7g} {extrema[1]}\n({fmt(lo['xyz_m'])}) mm\n"
            f"最大 {extrema[0][1]:.7g} {extrema[1]}\n({fmt(hi['xyz_m'])}) mm")
        return stats

    def probe(self):
        name,material=self.field_selection()
        xyz=[project.si(v,"mm") for v in self.probe_xyz.get().split(",")]
        require(len(xyz)==3,"输入三个坐标")
        data=results.probe(self.frame,name,xyz,material)
        value,unit=visual.display_scale(np.array([data["value"]]),data["unit"])
        self.probe_label.set(f"{value[0]:.7g} {unit}  ·  ID {data['id']}\n"
                            f"最近采样距离 {data['distance_m']*1000:.6g} mm  ·  {LOCATIONS[data['location']]}")
        return data

    def animate(self):
        require(self.dataset is not None,"先载入要播放的结果")
        if self.playing:
            self.playing=False
            return
        self.playing=True
        def move():
            if self.playing and self.dataset is not None:
                next_frame=(int(self.frame_index.get())%self.dataset.count)+1
                self.frame_index.set(str(next_frame))
                if self.safe(self.show_frame) is None:
                    self.playing=False
                else:
                    self.root.after(400,move)
        move()

    def plot_history(self,metric=None,axis_mode=None):
        require(self.dataset is not None,"先载入真实结果")
        d=self.dataset
        if metric is None:
            default="moving_ROI_C" if d.key.startswith("bpr") else "peak_abs_fibre_stress_Pa" if d.key=="phase6_structure" else "max_active_T_K"
            options=list(d.series[0])
            metric=simpledialog.askstring("历程或对比","输入数值列\n"+", ".join(options),initialvalue=default,parent=self.root)
            if not metric:
                return
        collection=[d]
        if d.key.startswith("bpr"):
            collection=[results.open_dataset(k) for k in ("bpr100","bpr150","bpr200","bpr150_fine")]
            if axis_mode is None:
                axis_mode="position" if messagebox.askyesno("比较横坐标","使用 A 束的实际打印位置？选否则使用物理时间。",parent=self.root) else "time"
        series=[]
        def column(row,key):
            val=row.get(key)
            return float(Fraction(str(val))) if val not in ("",None) else float("nan")
        try:
            for a in collection:
                require(metric in a.series[0],f"该账本没有 {metric} 列")
                key="A_x_m" if axis_mode=="position" else "time_s" if a.key.startswith("bpr") else "physical_time_s"
                x=np.array([column(r,key) for r in a.series])
                if axis_mode=="position":
                    x*=1000
                y=np.array([column(r,metric) for r in a.series])
                series.append((DATASETS.get(a.key,a.key),x,y))
        finally:
            for a in collection:
                if a is not d and hasattr(a,"close"):
                    a.close()
        window=tk.Toplevel(self.root)
        window.title("真实历程对比")
        window.geometry("900x570")
        panel=ttk.Frame(window,padding=11)
        panel.pack(fill="both",expand=True)
        actions=ttk.Frame(panel)
        actions.pack(fill="x")
        body=ttk.Frame(panel)
        body.pack(fill="both",expand=True)
        chart=Canvas(body)
        xlabel="A 束物理位置 (mm)" if axis_mode=="position" else "物理时间 (s)"
        visual.draw_traces(chart.fig,series,xlabel,metric)
        chart.canvas.draw()
        def save_curve(extension):
            path=self.choose_save(extension,metric+extension,[(extension.upper(),"*"+extension)])
            if path:
                visual.export_figure(chart.fig,path)
        self.button(actions,"导出 PNG",lambda:save_curve(".png"))
        self.button(actions,"导出 PDF",lambda:save_curve(".pdf"))
        return chart

    def export_probe(self):
        name,material=self.field_selection()
        span=simpledialog.askstring("探针历程","第一步,最后一步,步距",initialvalue=f"1,{self.dataset.count},1",parent=self.root)
        if not span:
            return
        first,last,stride=map(int,span.split(","))
        require(1 <= first <= last <= self.dataset.count and stride>0,"无效时间范围")
        xyz=[project.si(v,"mm") for v in self.probe_xyz.get().split(",")]
        require(len(xyz)==3,"输入三个坐标")
        path=self.choose_save(".csv","probe_history.csv",[("Excel UTF-8 CSV","*.csv")])
        if path:
            if self.dataset.key in DATASETS:
                key=self.dataset.key
                def write():
                    d=results.open_dataset(key)
                    try:
                        return results.write_probe_history(d,name,range(first-1,last,stride),xyz,path,material)
                    finally:
                        if hasattr(d,"close"):
                            d.close()
            else:
                d=self.dataset
                write=lambda:results.write_probe_history(d,name,range(first-1,last,stride),xyz,path,material)
            self.task("正在读取真实事件并导出探针历程",write,lambda p:self.status.set(f"已导出 {p}"))

    def export_dialog(self):
        name,material=self.field_selection()
        kind=simpledialog.askstring("导出结果", "输入 CSV、NPZ、VTU、PNG、PDF 或 LEDGER",initialvalue="CSV",parent=self.root)
        if not kind:
            return
        kind=kind.upper().strip()
        require(kind in {"CSV","NPZ","VTU","PNG","PDF","LEDGER"},"未知的导出格式")
        ext=".csv" if kind=="LEDGER" else "."+kind.lower()
        path=self.choose_save(ext,f"{self.frame.event}_{name}{ext}",[(kind,"*"+ext)])
        if not path:
            return
        if kind=="CSV":
            results.export_field(self.frame,name,path,material)
        elif kind=="NPZ":
            paths=results.export_bundle(self.frame,Path(path).with_suffix(""),name=name,material=material)
            path=str(paths)
        elif kind=="VTU":
            results.export_vtu(self.frame,name,path,material)
        elif kind=="LEDGER":
            from .cli import write_ledger
            write_ledger(self.dataset,path)
        else:
            visual.export_figure(self.result_chart.fig,path)
        self.status.set(f"已导出 {path}")


def launch(path=None):
    chart_runtime()
    root=tk.Tk()
    app=Workbench(root)
    if path is not None:
        app.open(path)
    root.mainloop()
