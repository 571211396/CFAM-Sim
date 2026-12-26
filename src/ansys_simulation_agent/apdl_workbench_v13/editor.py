"""Desktop editing controls for the substrate, layer and track recipe."""

from copy import deepcopy
import math
import tkinter as tk
from tkinter import messagebox, ttk

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_workbench import desktop, project
from ansys_simulation_agent.apdl_workbench_v12.laser_workflow import metres, size_text

from . import parametric, recipe


BOTTOM = {"AMBIENT":"随外露面对流", "CONVECTION":"单独对流（可设加热流体）", "ADIABATIC":"绝热"}
PATTERNS = {"SAME_DIRECTION":"同向", "SERPENTINE":"往复"}
PLACEMENT = ("随该层自动生成", "手填起点与终点", "起点、长度与方向")


def decimals(values):
    return ", ".join(size_text(value) for value in values)


def mm_vector(text, count, name):
    cells = text.replace("，",",").split(",")
    require(len(cells)==count, f"{name} 需要 {count} 个逗号分隔的 mm 数值")
    return [metres(cell,name) for cell in cells]


class Fields:
    def __init__(self, parent):
        self.parent = parent
        self.values = {}
        self.controls = {}
        self.parent.columnconfigure(1,weight=1)

    def add(self,key,label,value,choices=None):
        n = len(self.values)
        var = self.values[key] = tk.StringVar(self.parent,value=str(value))
        ttk.Label(self.parent,text=label).grid(row=n,column=0,sticky="w",padx=(0,10),pady=3)
        widget = (ttk.Combobox(self.parent,textvariable=var,values=choices,state="readonly",width=19) if choices else
                  ttk.Entry(self.parent,textvariable=var,width=21))
        widget.grid(row=n,column=1,sticky="ew",pady=3)
        self.controls[key]=widget

    def read(self):
        return {key:var.get().strip() for key,var in self.values.items()}


class Editor:
    def __init__(self,parent,doc,directory,apply):
        self.doc = parametric.upgrade(doc)
        self.apply_to_project = apply
        self.data = self.doc[recipe.KEY]
        self.layers = self.data["layers"]
        self.materials = tuple(str(i) for i in project.material_cards(doc,directory))
        self.window = tk.Toplevel(parent)
        self.window.title("基板与参数化打印道")
        self.window.transient(parent)
        self.window.minsize(851,650)
        self.window.geometry("985x735")
        body = ttk.Frame(self.window,padding=12)
        body.pack(fill="both",expand=True)
        forms = ttk.Frame(body)
        forms.pack(fill="x")
        for col in (0,1):
            forms.columnconfigure(col,weight=1,uniform="forms")
        left = ttk.LabelFrame(forms,text="独立基板",padding=9)
        right = ttk.LabelFrame(forms,text="打印工艺默认值",padding=9)
        left.grid(row=0,column=0,sticky="nsew",padx=(0,8))
        right.grid(row=0,column=1,sticky="nsew")
        self.base, self.printing = Fields(left), Fields(right)
        sub = self.data["substrate"]
        bnd = sub["bottom"]
        for key,label,value,choices in (
                ("origin","原点 X, Y, Z（mm）",decimals(sub["origin_m"]),None),
                ("size","长、宽、厚（mm）",decimals(sub["dimensions_m"]),None),
                ("mesh","最大网格 X, Y, Z（mm）",decimals(sub["mesh_m"]),None),
                ("material","材料编号",sub["material"],self.materials),
                ("angle","材料轴角度（°）",sub["material_angle_deg"],None),
                ("initial","基板及预置材料初温（℃）",f"{sub['initial_K']-273.15:.12g}",None),
                ("bottom","底面边界",BOTTOM[bnd["type"]],tuple(BOTTOM.values())),
                ("film","底面独立对流系数（W/m²·K）",bnd.get("film_W_m2K",doc["boundaries"]["film_W_m2K"]),None),
                ("ambient","底面流体温度（℃）",f"{bnd.get('ambient_K',doc['boundaries']['ambient_K'])-273.15:.12g}",None)):
            self.base.add(key,label,value,choices)
        self.base.controls["bottom"].bind("<<ComboboxSelected>>",lambda _:self.bottom_changed())
        self.bottom_changed()
        spec = self.data["deposition"]
        self.printing.add("dimensions","道长、道宽、层高（mm）",
                          decimals([spec[key] for key in ("length_m","width_m","height_m")]))
        self.printing.add("pitch","道中心间距（mm）",size_text(spec["pitch_m"]))
        self.printing.add("mesh","最大网格 X, Y, Z（mm）",decimals(spec["mesh_m"]))
        self.printing.add("speed","沉积、空走速度（mm/min）",
                          ", ".join(f"{60000*spec[key]:.12g}" for key in ("speed_m_s","travel_m_s")))
        self.printing.add("clearance","空走抬高量（mm）",size_text(spec["clearance_m"]))
        self.printing.add("waits","道间、层间等待（s）",f"{spec['track_wait_s']}, {spec['layer_wait_s']}")
        self.printing.add("retract","回拉时间（s）",spec["retract_s"])
        self.printing.add("cool","冷却时间（s）",spec["cool_s"])
        self.printing.add("release","冷却后结构释放事件","是" if spec.get("release_at_end") else "否",("否","是"))

        group = ttk.Frame(body)
        group.pack(fill="x",pady=(8,3))
        ttk.Label(group,text="打印层数").pack(side="left")
        self.layer_count = tk.StringVar(self.window,value=str(len(self.layers)))
        field = ttk.Spinbox(group,from_=1,to=recipe.MAX_LAYERS,textvariable=self.layer_count,width=5)
        field.pack(side="left",padx=7)
        field.bind("<Return>",lambda _:self.safe(self.resize))
        ttk.Button(group,text="更新层数",command=lambda:self.safe(self.resize)).pack(side="left",padx=(0,12))
        ttk.Label(group,text="空间联系采用共节点。基板不计入打印层，旧道需主动设为预置。",style="Sub.TLabel").pack(side="left")
        tables = ttk.Notebook(body)
        tables.pack(fill="both",expand=True)
        layer_tab, track_tab = ttk.Frame(tables,padding=5), ttk.Frame(tables,padding=5)
        tables.add(layer_tab,text="每层道数和铺放")
        tables.add(track_tab,text="逐道编辑")
        self.table = desktop.tree(layer_tab,{"layer":("打印层",80),"tracks":("道数",64),"direction":("方向 °",94),
            "material":("材料",65),"pattern":("路径方式",110),"order":("打印顺序",180),"prebuilt":("整层预置",85)},5)
        self.track_table = desktop.tree(track_tab,{"layer":("层",42),"track":("道",42),"start":("起点 XY mm",105),
            "end":("终点 XY mm",105),"length":("长 mm",63),"height":("宽×高 mm",82),
            "material":("材料",55),"speed":("mm/min",70),"kind":("初始状态",75)},5)
        ttk.Button(layer_tab,text="编辑选中层",command=lambda:self.safe(self.edit_layer)).pack(anchor="w",pady=4)
        tools = ttk.Frame(track_tab)
        tools.pack(fill="x",pady=4)
        for label, callback in (("编辑选中道",self.edit_track),("新增一道",self.add_track),("删除选中道",self.delete_track)):
            ttk.Button(tools,text=label,command=lambda fn=callback:self.safe(fn)).pack(side="left",padx=(0,8))
        for widget,handler in ((self.table,self.edit_layer),(self.track_table,self.edit_track)):
            widget.bind("<Double-1>",lambda _,fn=handler:self.safe(fn))
        tables.bind("<<NotebookTabChanged>>",lambda _:self.safe(self.update_tracks) if tables.index(tables.select())==1 else None)
        actions = ttk.Frame(body)
        actions.pack(fill="x",pady=(8,0))
        ttk.Button(actions,text="应用并更新模型预览",style="Primary.TButton",command=lambda:self.safe(self.apply)).pack(side="left")
        ttk.Button(actions,text="取消",command=self.window.destroy).pack(side="right")
        self.refresh()

    def safe(self, callback):
        try:
            return callback()
        except (ValueError,TypeError,KeyError,OverflowError) as error:
            messagebox.showerror("基板与打印道",str(error),parent=self.window)

    def bottom_changed(self):
        enabled = self.base.values["bottom"].get()==BOTTOM["CONVECTION"]
        for key in ("film","ambient"):
            self.base.controls[key].configure(state="normal" if enabled else "disabled")

    def resize(self):
        n = recipe.count(int(self.layer_count.get()),recipe.MAX_LAYERS,"打印层数")
        previous = len(self.layers)
        if n>previous:
            base = {key:value for key,value in self.layers[-1].items() if key not in ("order","track_overrides","prebuilt")}
            self.layers.extend(recipe.layer_defaults() | deepcopy(base) for _ in range(n-previous))
        if n<previous:
            del self.layers[n:]
        self.refresh()

    def refresh(self):
        selection = self.table.selection()
        rows = [(i,(i,row["tracks"],row["angle_deg"],row["material"],PATTERNS[row["pattern"]],
                    ", ".join(map(str,row["order"])) or "自然顺序","是" if row["prebuilt"] else "否")) for i,row in enumerate(self.layers,1)]
        desktop.replace_rows(self.table,rows)
        if selection and self.table.exists(selection[0]):
            self.table.selection_set(selection[0])
        self.update_tracks()

    def draft(self):
        doc = deepcopy(self.doc)
        data = doc[recipe.KEY]
        base, print_values = self.base.read(), self.printing.read()
        bottom = {"type":next(key for key,value in BOTTOM.items() if value==base["bottom"])}
        if bottom["type"]=="CONVECTION":
            bottom.update(ambient_K=project.si(base["ambient"],"C"),film_W_m2K=float(base["film"]))
        data["substrate"] = {"origin_m":mm_vector(base["origin"],3,"基板原点"),
                             "dimensions_m":mm_vector(base["size"],3,"基板尺寸"),
                             "mesh_m":mm_vector(base["mesh"],3,"基板网格"),"material":int(base["material"]),
                             "material_angle_deg":float(base["angle"]),"initial_K":project.si(base["initial"],"C"),"bottom":bottom}
        length,width,height = mm_vector(print_values["dimensions"],3,"打印尺寸")
        vs = print_values["speed"].replace("，",",").split(",")
        ws = print_values["waits"].replace("，",",").split(",")
        require(len(vs)==len(ws)==2,"速度和等待均需要两个逗号分隔的参数")
        data["deposition"] = {"length_m":length,"width_m":width,"height_m":height,
            "pitch_m":metres(print_values["pitch"],"道中心间距"),"mesh_m":mm_vector(print_values["mesh"],3,"打印网格"),
            "speed_m_s":project.si(vs[0],"mm/min"),"travel_m_s":project.si(vs[1],"mm/min"),
            "clearance_m":metres(print_values["clearance"],"抬高量"),"track_wait_s":ws[0].strip(),"layer_wait_s":ws[1].strip(),
            "retract_s":print_values["retract"],"cool_s":print_values["cool"],"release_at_end":print_values["release"]=="是"}
        return doc

    def update_tracks(self):
        selection = self.track_table.selection()
        tracks = parametric.resolve(self.draft()).tracks
        self.tracks = {(track.layer,track.number):track for track in tracks}
        rows = [(f"{t.layer}_{t.number}",(t.layer,t.number,decimals(t.start[:2]),decimals(t.end[:2]),
                                          size_text(math.dist(t.start,t.end)),
                                          f"{size_text(t.width)} × {size_text(t.height)}",
                                          t.material,f"{t.speed*60000:.8g}","预置" if t.prebuilt else "待沉积")) for t in tracks]
        desktop.replace_rows(self.track_table,rows)
        if selection and self.track_table.exists(selection[0]):
            self.track_table.selection_set(selection[0])

    def change_tracks(self, layer, *, remove=None, insert_after=None):
        draft = self.draft()
        number = parametric.edit_track_list(draft,layer,remove=remove,insert_after=insert_after)
        parametric.resolve(draft)
        self.layers[layer-1] = draft[recipe.KEY]["layers"][layer-1]
        self.refresh()
        if number is not None:
            self.track_table.selection_set(f"{layer}_{number}")

    def add_track(self):
        chosen = self.track_table.selection()
        if chosen:
            layer, number = map(int,chosen[0].split("_"))
        else:
            selected_layer = self.table.selection()
            require(selected_layer or len(self.layers)==1,"请先选择新增道所在的层")
            layer, number = (int(selected_layer[0]) if selected_layer else 1), None
        self.change_tracks(layer,insert_after=number)

    def delete_track(self):
        chosen = self.track_table.selection()
        require(chosen,"先选择要删除的打印道")
        layer, number = map(int,chosen[0].split("_"))
        self.change_tracks(layer,remove=number)

    def subform(self,title,entries,save,reset=None):
        window = tk.Toplevel(self.window)
        window.title(title)
        window.transient(self.window)
        panel = ttk.Frame(window,padding=12)
        panel.pack(fill="both",expand=True)
        fields = Fields(panel)
        for entry in entries:
            fields.add(*entry)
        buttons = ttk.Frame(window,padding=(12,0,12,9))
        buttons.pack(fill="x")

        def commit():
            try:
                save(fields.read())
            except (ValueError,KeyError,TypeError) as error:
                messagebox.showerror(title,str(error),parent=window)
            else:
                window.destroy()

        ttk.Button(buttons,text="保存设置",style="Primary.TButton",command=commit).pack(side="left")
        if reset:
            ttk.Button(buttons,text="恢复本层默认",command=lambda:(reset(),window.destroy())).pack(side="left",padx=8)
        ttk.Button(buttons,text="取消",command=window.destroy).pack(side="right")
        return window

    def edit_layer(self):
        chosen = self.table.selection()
        require(chosen,"先选择一个打印层")
        i = int(chosen[0])-1
        old = self.layers[i]

        def save(row):
            n = recipe.count(int(row["tracks"]),recipe.MAX_TRACKS,"每层道数")
            order = [int(x) for x in row["order"].replace("，",",").split(",") if x.strip()]
            require(not order or sorted(order)==list(range(1,n+1)),"顺序须包含 1 至道数的每个编号")
            require(all(int(k)<=n for k in old["track_overrides"]),"先清除将被删除的单道覆盖")
            item = old | {"tracks":n,"angle_deg":float(row["angle"]),"material":int(row["material"]),
                          "pattern":next(key for key,value in PATTERNS.items() if value==row["pattern"]),
                          "order":order,"prebuilt":row["prebuilt"]=="是","offset_xy_m":mm_vector(row["offset"],2,"层偏移")}
            if row["height"]:
                item["height_m"] = metres(row["height"],"层高",positive=True)
            else:
                item.pop("height_m",None)
            self.layers[i] = item
            try:
                self.refresh()
            except (ValueError,KeyError,TypeError):
                self.layers[i] = old
                self.refresh()
                raise

        return self.subform(f"第 {i+1} 打印层",(
            ("tracks","打印道数",old["tracks"],None),("angle","方向（°）",old["angle_deg"],None),
            ("material","材料编号",old["material"],self.materials),("pattern","打印方式",PATTERNS[old["pattern"]],tuple(PATTERNS.values())),
            ("order","道序号（留空为自然顺序）",", ".join(map(str,old["order"])),None),
            ("offset","层中心偏移 X,Y（mm）",decimals(old.get("offset_xy_m",[0.,0.])),None),
            ("height","层高 mm（留空沿用默认）",size_text(old["height_m"]) if "height_m" in old else "",None),
            ("prebuilt","整层初始存在","是" if old["prebuilt"] else "否",("否","是"))),save)

    def edit_track(self):
        selected = self.track_table.selection()
        require(selected,"先选择一条打印道")
        li,idx = map(int,selected[0].split("_"))
        track = self.tracks[li,idx]
        items = self.layers[li-1]["track_overrides"]
        old = items.get(str(idx),{})

        def save(row):
            data = {"material":int(row["material"]),"speed_m_s":project.si(row["speed"],"mm/min"),
                    "width_m":metres(row["width"],"道宽",positive=True),"prebuilt":row["prebuilt"]=="是"}
            if row["height"]:
                data["height_m"] = metres(row["height"],"道高",positive=True)
            if row["placement"] != PLACEMENT[0]:
                start = mm_vector(row["start"],2,"起点")
                end = (mm_vector(row["end"],2,"终点") if row["placement"] == PLACEMENT[1] else
                       parametric.endpoint(start,metres(row["length"],"道长",positive=True),float(row["direction"])))
                data.update(start_xy_m=start,end_xy_m=end)
            if row["wait"]:
                data["wait_after_s"] = str(recipe.duration(row["wait"],"该道等待"))
            if row["fiber"]:
                data["fiber_angle_deg"] = float(row["fiber"])
            if row["head"]:
                data["head_id"] = row["head"]
            items[str(idx)] = data
            try:
                self.update_tracks()
            except (ValueError,KeyError,TypeError):
                if old:
                    items[str(idx)] = old
                else:
                    items.pop(str(idx))
                raise

        def reset():
            items.pop(str(idx),None)
            self.safe(self.update_tracks)

        length = math.dist(track.start,track.end)
        direction = math.degrees(math.atan2(track.end[1]-track.start[1],track.end[0]-track.start[0]))
        return self.subform(f"第 {li} 层第 {idx} 道",(
            ("placement","位置编辑方式",PLACEMENT[1] if "start_xy_m" in old else PLACEMENT[0],PLACEMENT),
            ("start","绝对起点 X,Y（mm）",decimals(track.start[:2]),None),("end","绝对终点 X,Y（mm）",decimals(track.end[:2]),None),
            ("length","路径长度（mm）",size_text(length),None),("direction","路径方向（°）",f"{direction:.10g}",None),
            ("material","材料编号",track.material,self.materials),("speed","打印速度（mm/min）",f"{track.speed*60000:.12g}",None),
            ("width","道宽（mm）",size_text(track.width),None),
            ("height","道高（mm，留空沿用该层）",size_text(old["height_m"]) if "height_m" in old else "",None),
            ("wait","道后等待（s，留空沿用默认）",old.get("wait_after_s",""),None),
            ("fiber","纤维方向 °（留空随路径）",old.get("fiber_angle_deg",""),None),("head","已有打印头 ID（可选）",track.head or "",None),
            ("prebuilt","初始已存在","是" if track.prebuilt else "否",("否","是"))),save,reset)

    def apply(self):
        if int(self.layer_count.get())!=len(self.layers):
            self.resize()
        return self.apply_to_project(self,self.draft())
