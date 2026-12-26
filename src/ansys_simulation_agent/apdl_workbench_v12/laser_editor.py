"""Desktop inputs for beam geometry, power and reusable printer equipment."""

from copy import deepcopy
import re
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_workbench import desktop, project

from . import beams, laser_workflow as workflow


TRACKING = {"跟随喷嘴":"FOLLOW_NOZZLE","固定光斑":"FIXED","独立轨迹":"INDEPENDENT"}
FRAMES = {"喷嘴局部 XYZ":"NOZZLE_LOCAL","全局 XYZ":"GLOBAL_XYZ"}
POWER = {"有效吸收功率":"EFFECTIVE_W","入射功率 × 吸收率":"NOMINAL_W_TIMES_ABSORPTIVITY"}
PLANES = {"最高活动表面":"TOPMOST","指定外露网格面":"FIXED_TOP_Z"}
ANGLE = {"全局":"GLOBAL","随喷嘴":"NOZZLE"}
ACTIVITY = {"deposit":"沉积","travel":"空走","dwell":"停留","cool":"冷却"}
ADVANCED = (*workflow.CLOCK_KEYS,"trajectory")


def label_of(options, key):
    return next(name for name,value in options.items() if value == key)


class LaserEditor:
    def __init__(self, parent, draft, directory, action):
        self.draft, self.directory, self.action = draft,directory,action
        self.system = deepcopy(draft["laser_system"])
        self.geometry_only = bool(draft.get("geometry_review",{}).get("unresolved"))
        self.cards = ({} if self.geometry_only else project.material_cards(draft,directory))
        self.materials = {f"{mid}  {card['name']}":mid for mid,card in self.cards.items()}
        if self.geometry_only:
            self.materials = {f"{card['id']}  {card['name']}":card["id"] for card in draft["materials"]}
        self.selected = None
        self.head_vars = []
        self.window = tk.Toplevel(parent)
        self.window.title("激光与打印头")
        self.window.geometry("1020x715")
        self.window.minsize(885,685)
        self.window.transient(parent)
        self.vars = {k:tk.StringVar(self.window) for k in
                     ("id","head","tracking","frame","x","y","z","shape","size","r1","r2","angle","angle_frame",
                      "cutoff","plane","plane_z","basis","W","eta","reference")}
        self.enabled = tk.BooleanVar(self.window)
        self.clock = tk.BooleanVar(self.window)
        self.use_head_materials = tk.BooleanVar(self.window)
        self.active = {key:tk.BooleanVar(self.window) for key in ACTIVITY}
        self.alt = tk.StringVar(self.window)
        self.note = tk.StringVar(self.window)
        self.position_title = tk.StringVar(self.window)
        self.radius_title = tk.StringVar(self.window)
        self.error = tk.StringVar(self.window)
        self.widgets = {}

        bar = ttk.Frame(self.window,padding=(16,10))
        bar.pack(fill="x")
        ttk.Label(bar,text="激光与打印头",style="Section.TLabel").pack(side="left")
        for title, callback in (("载入设备模板",self.import_template),("保存设备模板",self.export_template)):
            ttk.Button(bar,text=title,command=lambda cb=callback:self.safe(cb)).pack(side="right",padx=4)
        self.tabs = ttk.Notebook(self.window)
        self.tabs.pack(fill="both",expand=True,padx=14)
        source_page,head_page = (ttk.Frame(self.tabs,padding=12) for _ in range(2))
        self.tabs.add(source_page,text="激光")
        self.tabs.add(head_page,text="打印头")
        self.source_panel(source_page)
        self.head_panel(head_page)
        footer = ttk.Frame(self.window,padding=(16,6,16,10))
        footer.pack(fill="x")
        ttk.Label(footer,textvariable=self.error,foreground="#A02C27",wraplength=450).pack(side="left",fill="x",expand=True)
        for title,action,primary in (("取消",self.window.destroy,False),("应用到项目",lambda:self.compile(True),True),
                                      ("预览载荷",lambda:self.compile(False),False)):
            ttk.Button(footer,text=title,command=lambda cb=action:self.safe(cb),
                       style="Primary.TButton" if primary else "TButton").pack(side="right",padx=4)
        self.refresh_heads()
        self.refresh_sources(0)

    def safe(self, action):
        try:
            self.error.set("")
            return action()
        except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
            self.error.set(str(exc))
            return None

    def fields(self, parent, pairs):
        row = ttk.Frame(parent)
        row.pack(fill="x",pady=3)
        for col,(key,label,options,width) in enumerate(pairs):
            ttk.Label(row,text=label if isinstance(label,str) else "",textvariable=label if not isinstance(label,str) else ""
                      ).grid(row=0,column=2*col,sticky="w",padx=(0,5))
            if options:
                widget = ttk.Combobox(row,textvariable=self.vars[key],values=tuple(options),state="readonly",width=width)
            else:
                widget = ttk.Entry(row,textvariable=self.vars[key],width=width)
            widget.grid(row=0,column=2*col+1,sticky="ew",padx=(0,12))
            self.widgets[key] = widget
        return row

    def source_panel(self,page):
        left = ttk.Frame(page,padding=(0,0,12,0))
        left.pack(side="left",fill="y")
        ttk.Label(left,text="项目光束").pack(anchor="w",pady=(0,7))
        self.list = tk.Listbox(left,width=22,height=13,exportselection=False,activestyle="none",
                               bg=desktop.PANEL,fg=desktop.INK,selectbackground="#CDE8EA",
                               selectforeground=desktop.INK,relief="solid",borderwidth=1)
        self.list.pack(fill="both",expand=True)
        self.list.bind("<<ListboxSelect>>",lambda _event:self.safe(self.select))
        commands = ttk.Frame(left)
        commands.pack(fill="x",pady=7)
        ttk.Button(commands,text="添加",command=lambda:self.safe(self.add)).pack(side="left")
        ttk.Button(commands,text="移除",command=lambda:self.safe(self.remove)).pack(side="left",padx=4)

        front = ttk.Frame(page)
        front.pack(side="left",fill="both",expand=True)
        self.placeholder = ttk.Label(front,text="添加光束，或载入常用设备模板。",style="Sub.TLabel")
        self.form = ttk.Frame(front)
        row = self.fields(self.form,[("id","光束 ID",None,15),("head","关联打印头",("（不限）",),14)])
        ttk.Checkbutton(row,text="启用",variable=self.enabled).grid(row=0,column=4,sticky="w")
        placement = ttk.LabelFrame(self.form,text="光斑位置",padding=(9,4,2,3))
        placement.pack(fill="x",pady=4)
        self.fields(placement,[("tracking","运动方式",TRACKING,13),("frame","偏移坐标系",FRAMES,15)])
        self.fields(placement,[("x",self.position_title,None,11),("y","Y (mm)",None,11),("z","Z (mm)",None,11)])
        ttk.Label(placement,text="局部 X 向前为预热，向后为补热。位置表示光斑参考点。",style="Sub.TLabel").pack(anchor="w",pady=(0,3))
        spot = ttk.LabelFrame(self.form,text="光斑几何",padding=(9,4,2,3))
        spot.pack(fill="x",pady=4)
        self.fields(spot,[("shape","形状",("圆形","椭圆"),7),("size","输入尺寸",("半径","直径"),7),
                          ("r1",self.radius_title,None,9),("r2","第 2 轴 (mm)",None,9)])
        self.fields(spot,[("angle","椭圆角 (°)",None,8),("angle_frame","角度基准",ANGLE,8),("cutoff","截断半径倍数",None,8)])
        self.fields(spot,[("plane","受照面",PLANES,16),("plane_z","网格面 Z (mm)",None,9)])
        heat = ttk.LabelFrame(self.form,text="功率与工艺时段",padding=(9,4,2,3))
        heat.pack(fill="x",pady=4)
        self.fields(heat,[("basis","功率定义",POWER,19),("W","功率 (W)",None,10),("eta","吸收率",None,7)])
        self.fields(heat,[("reference","参数来源",None,54)])
        row = ttk.Frame(heat)
        row.pack(fill="x",pady=4)
        for key,label in ACTIVITY.items():
            ttk.Checkbutton(row,text=label,variable=self.active[key]).pack(side="left",padx=(0,7))
        ttk.Button(row,text="时间表、功率曲线与独立轨迹",command=lambda:self.safe(self.advanced)).pack(side="right",padx=3)
        ttk.Label(self.form,textvariable=self.note,style="Sub.TLabel",wraplength=625).pack(anchor="w",pady=4)
        for key in ("shape","basis","plane"):
            self.widgets[key].bind("<<ComboboxSelected>>",lambda _event:self.update_labels())
        self.widgets["tracking"].bind("<<ComboboxSelected>>",lambda _event:self.tracking_changed())
        self.widgets["size"].bind("<<ComboboxSelected>>",lambda _event:self.safe(self.switch_size))

    def head_panel(self, page):
        ttk.Label(page,text="按当前项目材料绑定打印头。出生温度取对应材料卡。",style="Sub.TLabel").pack(anchor="w",pady=(0,9))
        self.head_table = ttk.Frame(page)
        self.head_table.pack(fill="x")
        bar = ttk.Frame(page)
        bar.pack(fill="x",pady=12)
        ttk.Button(bar,text="添加打印头",command=lambda:self.safe(self.add_head)).pack(side="left")
        ttk.Label(bar,text="未绑定打印道的交替顺序").pack(side="left",padx=(14,6))
        ttk.Entry(bar,textvariable=self.alt,width=34).pack(side="left")
        ttk.Label(page,text="输入打印头 ID，逗号分隔。路径中的显式头绑定优先。",style="Sub.TLabel").pack(anchor="w")
        if not self.geometry_only and "device_provenance" not in self.draft:
            ttk.Checkbutton(page,text="按打印头绑定更新项目中沉积事件的材料",variable=self.use_head_materials).pack(anchor="w",pady=12)
        ttk.Checkbutton(page,text="设备模板包含当前工艺时间表、功率曲线和独立轨迹",variable=self.clock).pack(anchor="w",pady=12)

    def refresh_heads(self):
        for widget in self.head_table.winfo_children():
            widget.destroy()
        for col,header in enumerate(("打印头 ID","本项目材料","设备或工艺来源")):
            ttk.Label(self.head_table,text=header).grid(row=0,column=col,sticky="w",padx=6)
        self.head_table.columnconfigure(2,weight=1)
        self.head_vars = []
        for i,head in enumerate(self.system.get("heads",[]),1):
            material = tk.StringVar(self.window,value=next((name for name,mid in self.materials.items()
                                                           if mid==head.get("material")),""))
            source = tk.StringVar(self.window,value=head.get("source",""))
            self.head_vars.append((material,source))
            ttk.Label(self.head_table,text=head["id"]).grid(row=i,column=0,sticky="w",padx=6)
            ttk.Combobox(self.head_table,textvariable=material,values=tuple(self.materials),state="readonly",width=26
                         ).grid(row=i,column=1,sticky="ew",padx=6,pady=3)
            ttk.Entry(self.head_table,textvariable=source,width=33).grid(row=i,column=2,sticky="ew",padx=6)
            ttk.Button(self.head_table,text="移除",command=lambda j=i-1:self.safe(lambda:self.remove_head(j))
                       ).grid(row=i,column=3,padx=6)
        self.alt.set(", ".join(self.system.get("alternation",[])))
        self.widgets["head"].configure(values=("（不限）",*(h["id"] for h in self.system.get("heads",[]))))

    def store_heads(self, *, complete):
        for head,(m,s) in zip(self.system.get("heads",[]),self.head_vars,strict=True):
            material = self.materials.get(m.get())
            require(not complete or material is not None, f"请为打印头 {head['id']} 选择本项目材料")
            head.update(material=material,source=s.get().strip())
            if material in self.cards:
                head["deposition_temperature_K"] = self.cards[material]["thermal"]["birth_K"]
        self.system["alternation"] = [t.strip() for t in self.alt.get().replace("，",",").split(",") if t.strip()]

    def add_head(self):
        name = simpledialog.askstring("添加打印头","输入打印头 ID",parent=self.window)
        if not name:
            return
        require(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*",name) and name not in {h["id"] for h in self.system.get("heads",[])},
                "打印头 ID 须唯一，可用 ASCII 字母、数字、下划线或短横线")
        self.store_heads(complete=False)
        self.system.setdefault("heads",[]).append({"id":name})
        self.refresh_heads()

    def remove_head(self,index):
        self.store_heads(complete=False)
        head = self.system["heads"].pop(index)["id"]
        self.system["alternation"] = [h for h in self.system["alternation"] if h!=head]
        self.refresh_heads()

    def refresh_sources(self,index):
        self.list.delete(0,"end")
        rows = self.system["sources"]
        for source in rows:
            self.list.insert("end",f"{source['id']}   {'开' if source['enabled'] else '关'}")
        self.selected = None
        if rows:
            self.list.selection_set(index)
            self.load(index)
        else:
            self.form.pack_forget()
            self.placeholder.pack(anchor="w",pady=12)

    def select(self):
        selection = self.list.curselection()
        if not selection or selection[0] == self.selected:
            return
        try:
            self.store_source()
        except ValueError:
            self.list.selection_clear(0,"end")
            self.list.selection_set(self.selected)
            raise
        if self.selected is not None:
            saved = self.system["sources"][self.selected]
            old = self.selected
            self.list.delete(old)
            self.list.insert(old,f"{saved['id']}   {'开' if saved['enabled'] else '关'}")
        self.list.selection_clear(0,"end")
        self.list.selection_set(selection[0])
        self.load(selection[0])

    def load(self,index):
        source = self.system["sources"][index]
        self.selected = index
        self.placeholder.pack_forget()
        self.form.pack(fill="both",expand=True)
        track = source.get("tracking","FOLLOW_NOZZLE")
        offset_frame,position = beams.offset_of(source) if track=="FOLLOW_NOZZLE" else (
            "GLOBAL_XYZ",source.get("center_m",["","",""]))
        p = source.get("power",{})
        spot = source.get("spot",{})
        r1,r2 = workflow.radii(source)
        surface = source.get("surface",{"type":"TOPMOST"})
        self.input_diameter = False
        self.tracking = track
        values = {"id":source["id"],"head":source.get("head_id") or "（不限）",
                  "tracking":label_of(TRACKING,track),"frame":label_of(FRAMES,offset_frame),
                  "shape":"椭圆" if spot else "圆形","size":"半径",
                  "r1":workflow.size_text(r1),"r2":workflow.size_text(r2),"angle":spot.get("angle_deg",0.),
                  "angle_frame":label_of(ANGLE,spot.get("angle_frame","GLOBAL")),"cutoff":source["cutoff_radius_ratio"],
                  "plane":label_of(PLANES,surface["type"]),"plane_z":workflow.size_text(surface["z_m"]) if "z_m" in surface else "",
                  "basis":label_of(POWER,p.get("basis","EFFECTIVE_W")),"W":p.get("W",""),"eta":p.get("absorptivity",""),
                  "reference":p.get("source","")}
        values.update({k:workflow.size_text(x) if x!="" else "" for k,x in zip("xyz",position,strict=True)})
        for k,v in values.items():
            self.vars[k].set(v)
        self.enabled.set(source["enabled"])
        for key,var in self.active.items():
            var.set(key in source.get("active_kinds",["deposit"]))
        self.update_labels()

    def update_labels(self):
        following = self.tracking=="FOLLOW_NOZZLE"
        self.position_title.set("偏移 X (mm)" if following else "中心 X (mm)")
        self.radius_title.set("1/e² "+self.vars["size"].get()+" (mm)")
        self.widgets["frame"].configure(state="readonly" if following else "disabled")
        for k in "xyz":
            self.widgets[k].configure(state="disabled" if self.tracking=="INDEPENDENT" else "normal")
        ellipse = self.vars["shape"].get()=="椭圆"
        for k in ("r2","angle","angle_frame"):
            self.widgets[k].configure(state=("readonly" if k=="angle_frame" else "normal") if ellipse else "disabled")
        self.widgets["plane_z"].configure(state="normal" if self.vars["plane"].get()=="指定外露网格面" else "disabled")
        self.widgets["basis"].configure(state="disabled" if self.geometry_only else "readonly")
        for k in ("W","reference","eta"):
            allowed = not self.geometry_only and (k!="eta" or POWER[self.vars["basis"].get()]!="EFFECTIVE_W")
            self.widgets[k].configure(state="normal" if allowed else "disabled")
        source = self.system["sources"][self.selected]
        clock = " · ".join(text for key,text in zip(ADVANCED,("启停窗口","路径窗口","功率曲线","独立轨迹"),strict=True)
                           if key in source)
        basis = "几何项目以单位功率显示受照比例。" if self.geometry_only else "吸收率只用于入射功率。"
        self.note.set(basis + (f"  已配置 {clock}" if clock else ""))

    def tracking_changed(self):
        new = TRACKING[self.vars["tracking"].get()]
        if new!=self.tracking:
            for key in "xyz":
                self.vars[key].set("")
            self.tracking = new
        self.update_labels()

    def switch_size(self):
        new = self.vars["size"].get()=="直径"
        keys = ("r1","r2") if self.vars["shape"].get()=="椭圆" else ("r1",)
        try:
            values = {key:workflow.metres(self.vars[key].get(),"光斑尺寸",diameter=self.input_diameter,positive=True)
                      for key in keys}
        except ValueError:
            self.vars["size"].set("直径" if self.input_diameter else "半径")
            raise
        for key in ("r1","r2"):
            self.vars[key].set(workflow.size_text(values.get(key,values["r1"]),diameter=new))
        self.input_diameter = new
        self.update_labels()

    def store_source(self):
        if self.selected is None:
            return
        row = deepcopy(self.system["sources"][self.selected])
        val = {k:v.get().strip() for k,v in self.vars.items()}
        require(val["id"] and all(val["id"]!=s["id"] for i,s in enumerate(self.system["sources"]) if i!=self.selected),
                "光束 ID 须非空且唯一")
        kinds = [k for k,var in self.active.items() if var.get()]
        require(bool(kinds), "请选择至少一个允许加载的工艺状态")
        row.update(id=val["id"],enabled=self.enabled.get(),active_kinds=kinds,tracking=self.tracking,
                   cutoff_radius_ratio=workflow.number(val["cutoff"],"截断半径倍数",minimum=0.,strict_min=True))
        row.pop("head_id",None)
        if val["head"]!="（不限）":
            row["head_id"] = val["head"]
        for field in ("offset_frame","offset_m","center_m"):
            row.pop(field,None)
        if self.tracking!="INDEPENDENT":
            row.pop("trajectory",None)
            position = [workflow.metres(val[k],f"{k.upper()} (mm)") for k in "xyz"]
            if self.tracking=="FOLLOW_NOZZLE":
                row.update(offset_frame=FRAMES[val["frame"]],offset_m=position)
            else:
                row["center_m"] = position
        r1 = workflow.metres(val["r1"],"第一轴光斑尺寸",diameter=self.input_diameter,positive=True)
        row.pop("radius_m",None)
        row.pop("spot",None)
        if val["shape"]=="圆形":
            row["radius_m"] = r1
        else:
            r2 = workflow.metres(val["r2"],"第二轴光斑尺寸",diameter=self.input_diameter,positive=True)
            row["spot"] = {"radii_m":[r1,r2],"angle_deg":workflow.number(val["angle"],"椭圆角"),
                           "angle_frame":ANGLE[val["angle_frame"]]}
        row["surface"] = {"type":PLANES[val["plane"]]}
        if row["surface"]["type"]=="FIXED_TOP_Z" and val["plane_z"]:
            row["surface"]["z_m"] = workflow.metres(val["plane_z"],"网格面 Z")
        if not self.geometry_only:
            row["power"] = {"basis":POWER[val["basis"]],"W":workflow.number(val["W"],"功率 (W)",minimum=0.),
                            "source":val["reference"]}
            if row["power"]["basis"]!="EFFECTIVE_W":
                row["power"]["absorptivity"] = workflow.number(val["eta"],"吸收率",minimum=0.,maximum=1.)
            require(val["reference"], "请填写功率或吸收率的参数来源")
        self.system["sources"][self.selected] = row

    def advanced(self):
        self.store_source()
        source = self.system["sources"][self.selected]
        fields = desktop.edit_json(self.window,"工艺时间表、功率曲线与独立轨迹（秒、米）",
                                   {k:source[k] for k in ADVANCED if k in source})
        if fields is not None:
            require(isinstance(fields,dict) and set(fields)<=set(ADVANCED), "只填写启停、功率和轨迹字段")
            require("trajectory" not in fields or self.tracking=="INDEPENDENT", "先选择「独立轨迹」")
            for key in ADVANCED:
                source.pop(key,None)
            source.update(fields)
            self.update_labels()

    def add(self):
        self.store_source()
        source = deepcopy(beams.EXAMPLE_SOURCE)
        ids = {p["id"] for p in self.system["sources"]}
        name = next(f"laser_{i}" for i in range(1,len(ids)+2) if f"laser_{i}" not in ids)
        source.update(id=name,enabled=False,radius_m=self.draft["laser"]["radius_m"])
        if self.geometry_only:
            source.pop("power")
        else:
            source["power"]["source"] = "新建设定 · 0 W"
        self.system["sources"].append(source)
        self.refresh_sources(len(self.system["sources"])-1)

    def remove(self):
        if self.selected is not None:
            index = self.selected
            self.system["sources"].pop(index)
            self.refresh_sources(max(0,min(index,len(self.system["sources"])-1)))

    def compile(self, apply):
        self.store_source()
        self.store_heads(complete=True)
        draft = workflow.with_device(self.draft,self.system,adopt_materials=self.use_head_materials.get())
        return self.action(self,draft,apply)

    def export_template(self):
        self.store_source()
        self.store_heads(complete=False)
        name = simpledialog.askstring("设备模板","设备或配置名称",parent=self.window)
        if not name:
            return
        path = filedialog.asksaveasfilename(parent=self.window,title="保存激光设备模板",initialdir=desktop.WORKBENCH,
                                            initialfile="laser_device.laser.json",defaultextension=".laser.json",
                                            filetypes=[("激光设备模板","*.laser.json")])
        if path:
            result = workflow.save_template(path,name,self.system,include_clock=self.clock.get())
            self.error.set("")
            self.window.title(f"激光与打印头 · {result.name}")

    def import_template(self):
        path = filedialog.askopenfilename(parent=self.window,title="载入激光设备模板",initialdir=desktop.WORKBENCH,
                                            filetypes=[("激光设备模板","*.laser.json")])
        if path and messagebox.askyesno("载入设备模板",
                                        "用该模板替换当前草稿的光束和打印头设置？应用前请核对功率及吸收率是否适用于当前材料。",
                                        parent=self.window):
            self.system = workflow.load_template(path,geometry_only=self.geometry_only)
            self.refresh_heads()
            self.refresh_sources(0)
            if self.head_vars:
                self.tabs.select(1)
                self.error.set("请选择各打印头在当前项目中使用的材料")
