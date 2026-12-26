"""Build and inspect a laser comparison from the project's current settings."""

from pathlib import Path
import re
import tkinter as tk
from tkinter import filedialog, ttk

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_workbench import desktop, project

from . import laser_workflow as workflow


class LaserStudy:
    def __init__(self,parent,doc,preview,save,open_case):
        self.doc,self.preview,self.save,self.open_case = doc,preview,save,open_case
        ids = [s["id"] for s in doc["laser_system"]["sources"]]
        require(len(ids)>=2, "请先在「编辑激光和打印头」配置两束光")
        self.window = tk.Toplevel(parent)
        self.window.title("激光对照与参数扫描")
        self.window.geometry("910x595")
        self.window.minsize(820,570)
        self.window.transient(parent)
        self.error = tk.StringVar(self.window)
        self.a = tk.StringVar(self.window,value="A" if "A" in ids and "B" in ids else ids[0])
        self.b = tk.StringVar(self.window,value="B" if "A" in ids and "B" in ids else ids[1])
        self.specs = []
        self.records = {}
        self.axes = {}
        panel = ttk.Frame(self.window,padding=16)
        panel.pack(fill="both",expand=True)
        ttk.Label(panel,text="激光对照与参数扫描",style="Section.TLabel").pack(anchor="w",pady=(0,10))
        row = ttk.Frame(panel)
        row.pack(fill="x",pady=3)
        for label,var in (("A 束",self.a),("B 束",self.b)):
            ttk.Label(row,text=label).pack(side="left",padx=(0,5))
            ttk.Combobox(row,textvariable=var,values=ids,state="readonly",width=17).pack(side="left",padx=(0,14))
        self.button(row,"列出仅 A、仅 B、双开、全关",self.choices)

        group = ttk.LabelFrame(panel,text="扫描值",padding=(10,4))
        group.pack(fill="x",pady=9)
        fields = (("两束纵向间距 (mm)","gap_mm"),("两束总有效功率 (W)","total_effective_W"),
                  ("A 束占比 (%)","share_a_pct"),("A 束 1/e² 直径 (mm)","diameter_a_mm"),
                  ("B 束 1/e² 直径 (mm)","diameter_b_mm"))
        for i,(label,key) in enumerate(fields):
            r,c = divmod(i,2)
            ttk.Label(group,text=label).grid(row=r,column=2*c,sticky="w",padx=(0,6),pady=3)
            var = self.axes[key] = tk.StringVar(self.window)
            ttk.Entry(group,textvariable=var,width=18).grid(row=r,column=2*c+1,padx=(0,15),sticky="ew")
            group.columnconfigure(2*c+1,weight=1)
        ttk.Button(group,text="列出扫描组合",command=lambda:self.safe(self.scan)).grid(row=2,column=2,columnspan=2,sticky="e")
        ttk.Label(panel,text="用逗号分隔多个数值，留空沿用基准。纵向间距绕两束中点调整。两束保留各自时窗，其他光束关闭。",
                  style="Sub.TLabel",wraplength=790).pack(anchor="w",pady=(0,7))
        self.table = desktop.tree(panel,{"case":("工况",100),"condition":("开关或扫描设定",395),"state":("编译状态",145)},5)
        ttk.Label(panel,textvariable=self.error,style="Sub.TLabel",wraplength=790).pack(anchor="w",pady=5)
        actions = ttk.Frame(panel)
        actions.pack(fill="x")
        for label,callback in (("预览所选载荷",self.preview_selected),("保存列表为独立工况",self.write),("打开已保存工况",self.open_selected)):
            self.button(actions,label,callback,primary=callback==self.write)
        self.choices()

    def button(self,row,label,action,primary=False):
        ttk.Button(row,text=label,command=lambda:self.safe(action),style="Primary.TButton" if primary else "TButton"
                   ).pack(side="left",padx=(0,8),pady=3)

    def safe(self, action):
        try:
            self.error.set("")
            return action()
        except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
            self.error.set(str(exc))
            return None

    def reset(self,specs):
        self.records = {}
        self.specs = specs
        self.refresh()

    def choices(self):
        a,b = self.a.get(),self.b.get()
        workflow.pair_of(self.doc["laser_system"],a,b)
        self.reset(workflow.presets(a,b))

    def scan(self):
        a,b = self.a.get(),self.b.get()
        workflow.pair_of(self.doc["laser_system"],a,b)
        axes = {key:[workflow.number(raw,key) for raw in re.split(r"[,，\s]+",var.get().strip()) if raw]
                for key,var in self.axes.items()}
        specs = workflow.scan_specs(a,b,axes)
        for spec in specs:
            workflow.variant(self.doc,spec)
        self.reset(specs)

    def refresh(self):
        selected = self.table.selection()
        rows = []
        labels = dict(zip(workflow.SCAN_FIELDS,("间距 mm","总有效 W","A 占比 %","A 直径 mm","B 直径 mm"),strict=True))
        for s in self.specs:
            name = s["name"]
            condition = "，".join(f"{k} {'开' if flag else '关'}" for k,flag in zip(s["beams"],s["enabled"],strict=True))
            if any(key in s for key in labels):
                condition = "，".join(f"{label} {s[key]:g}" for key,label in labels.items() if key in s)
            record = self.records.get(name,{})
            state = "已编译" if record.get("project") else "参数待修正" if record else "待编译"
            rows.append((name,(s.get("label",name),condition,state)))
        desktop.replace_rows(self.table,rows)
        if rows:
            self.table.selection_set(selected[0] if selected and self.table.exists(selected[0]) else rows[0][0])

    def selected(self):
        selection = self.table.selection()
        require(bool(selection), "请选择一个工况")
        return next(item for item in self.specs if item["name"]==selection[0])

    def preview_selected(self):
        spec = self.selected()
        return self.preview(self,workflow.variant(self.doc,spec))

    def write(self):
        where = filedialog.asksaveasfilename(parent=self.window,title="输入新的工况目录名",initialdir=desktop.WORKBENCH,
                                            initialfile=f"{self.doc['project_id']}_lasers",defaultextension=".json",
                                            filetypes=[("工况目录名","*.json")])
        if where:
            return self.save(self,self.specs,project.output_directory(Path(where).with_suffix("")))

    def saved(self, result):
        self.records = {row["name"]:row for row in result["cases"]}
        self.refresh()
        blocked = [r for r in self.records.values() if not r.get("project")]
        self.error.set(f"已保存 {len(self.records)-len(blocked)} 个独立项目 · {Path(result['base']).parent}"
                       +(f" · {blocked[0]['name']}：{blocked[0]['detail']}" if blocked else ""))

    def open_selected(self):
        found = self.records.get(self.selected()["name"],{})
        require(found.get("project"),found.get("detail","先保存工况列表"))
        self.open_case(found["project"])
