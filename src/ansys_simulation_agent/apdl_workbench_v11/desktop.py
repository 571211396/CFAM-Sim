"""V1.1 tools on the existing Workbench desktop and result renderer."""

from copy import deepcopy
from pathlib import Path
import re
import subprocess
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file
from ansys_simulation_agent.apdl_workbench import cli as legacy_cli, desktop, native, project, results

from . import VERSION, cli, continuation, materials, production, recovery, research, result_access, robot, sources, structure


class Workbench(desktop.Workbench):
    def __init__(self, root):
        self.production_path = None
        self.native_evidence = None
        self.prepared_structure = None
        self.robot_path = None
        super().__init__(root)
        root.title(f"APDL 科研工作台 {VERSION}")
        header = root.winfo_children()[0]
        for label in header.winfo_children():
            if label.cget("text") == "V1.0":
                label.configure(text=f"V{VERSION}")
        self.research_page()

    def research_page(self):
        page = ttk.Frame(self.tabs, padding=16)
        self.pages["research"] = page
        self.tabs.insert(3, page, text="科研工具")
        self.section(page, "科研工具", "使用当前项目、独立材料卡或已提交的原生结果")
        for heading, actions in (
            ("生产与恢复", (("导出生产计划", self.plan), ("规模估算", self.estimate),
                           ("变量步长检查点回放", self.replay_dialog),
                           ("发布同线程续算对照", self.continuation_dialog))),
            ("结构阶段", (("生成顺序热阶段", self.thermal_stage), ("编译结构事件", self.structure_input),
                        ("发布合格结构事件", self.publish_structure_dialog))),
            ("工艺与材料", (("机械臂 XYZCF 预览", self.robot_dialog), ("应用已审核路径映射", self.apply_robot_profile),
                          ("编辑激光和打印头", self.source_dialog), ("编辑属性表", self.table_dialog),
                          ("保存材料版本", self.material_version))),
            ("工况", (("生成参数工况", self.scan_dialog),)),
        ):
            group = ttk.LabelFrame(page, text=heading, padding=9)
            group.pack(fill="x", pady=6)
            for text, callback in actions:
                self.button(group, text, callback)
        self.research_text = tk.Text(page, bg="#F5F8FC", fg=desktop.INK, font=("Consolas", 10),
                                     relief="flat", padx=12, pady=10, wrap="word", state="disabled")
        self.research_text.pack(fill="both", expand=True, pady=(10, 0))

    def report_research(self, data):
        self.tabs.select(self.pages["research"])
        self.text(self.research_text, data)
        self.status.set("科研操作完成")

    def target(self, title, extension, suggested):
        chosen = filedialog.asksaveasfilename(parent=self.root, title=title, defaultextension=extension,
                                              initialfile=suggested, filetypes=[("项目产物", "*" + extension)])
        return project.output_directory(chosen) if chosen else None

    def open(self, path):
        self.native_evidence = self.prepared_structure = self.robot_path = None
        body = project.load_json(path)
        self.production_path = None
        if body.get("schema") == production.PRODUCTION_SCHEMA:
            p = Path(path).resolve(strict=True)
            data, _, _ = production.load(p)
            super().open(desktop.LIBRARY / "demo_bpr.apdl.json")
            self.production_path = p
            self.title.set(data["title"])
            self.data_pick.set(desktop.DATASETS[data["archive"]["key"]])
            self.status.set(f"{data['title']} · {data['backend']}")
        else:
            super().open(path)

    def new_project(self, identifier, title=None):
        self.production_path = self.native_evidence = self.prepared_structure = self.robot_path = None
        return super().new_project(identifier, title)

    def save(self, path):
        require(self.production_path is None, "归档生产项目通过已验证的生产配置创建和引用")
        return super().save(path)

    def open_production_dialog(self):
        path = filedialog.askopenfilename(parent=self.root, title="选择生产项目", filetypes=[("生产项目", "*.apdl.json")])
        if path:
            self.open(path)
            require(self.production_path is not None, "选定文件属于小型项目入口")
            self.task("正在校验生产时钟与冷却、出生及双束轨迹",
                      lambda: production.plan(self.production_path), self.report_research)

    def model(self):
        require(self.production_path is None, "生产项目使用独立生产计划和已封存预览")
        if "laser_system" in self.doc:
            doc = self.edit_form()
            return sources.compile_document(doc, self.path.parent if self.path else desktop.LIBRARY)
        return super().model()

    def preview(self):
        if self.production_path:
            data = project.load_json(self.production_path)
            return self.preview_bpr([data["archive"]["key"]])
        return super().preview()

    def validate(self):
        if self.production_path:
            return production.plan(self.production_path)
        return super().validate()

    def plan(self):
        if self.production_path:
            target = self.target("导出生产时钟和求解计划", ".json", "PRODUCTION_PLAN.json")
            if target:
                p = self.production_path
                self.task("正在逐步核对生产时钟、出生与双束轨迹", lambda: production.plan(p, target), self.report_research)
        elif "laser_system" in self.doc:
            model = self.model()
            self.show_execution(native.summary(model) | {"readiness": "OFFLINE_MULTISOURCE"})
        else:
            return super().plan()

    def estimate(self):
        if self.production_path:
            return self.report_research(production.plan(self.production_path))
        self.report_research(production.scale_envelope(self.saved_for_build()))

    def build(self):
        if self.production_path:
            return self.plan()
        if "laser_system" not in self.doc:
            return super().build()
        path = self.saved_for_build()
        target = path.parent / f"build_{self.doc['project_id']}_sources_{project.identity(self.doc)[:10].lower()}"
        self.task("正在按源映射并核对离线热平衡", lambda: sources.build(path, target), self.show_execution)

    def publish(self):
        require(self.production_path is None, "请选择生产计划中绑定的单次生产候选")
        require("laser_system" not in self.doc, "通用多热源当前支持离线编译，原生发布需独立回归")
        return super().publish()

    def choose_candidate(self):
        if super().choose_candidate() is None and self.candidate and cli.is_structural(self.candidate):
            structure.verify(self.candidate)

    def refresh_status(self):
        require(self.candidate is not None, "先选择已发布候选")
        data = recovery.status(self.candidate, self.native_evidence)
        self.run_overview.set(f"{data['observed_state']} · POST {data['committed_POST']}")
        self.show_execution(data)
        return data

    def request_paths(self):
        paths = super().request_paths()
        if paths:
            _, _, evidence = paths
            require(evidence.parent == native.smp.RUNS and re.fullmatch(r"[a-zA-Z0-9_-]+", evidence.name)
                    and not evidence.exists(), "证据目录需为注册表内尚未使用的 ASCII 名称")
        return paths

    def submit_native(self, argv, candidate=None, evidence=None):
        require(self.livesolver is None or self.livesolver.poll() is not None, "本界面已有原生任务")
        self.native_evidence = evidence

        def run():
            self.livesolver = subprocess.Popen(argv, cwd=desktop.PROJECT, stdout=subprocess.PIPE,
                                               stderr=subprocess.PIPE, encoding="utf-8",
                                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            output, error = self.livesolver.communicate()
            return {"controller_exit_code": self.livesolver.returncode, "controller_report": output, "controller_stderr": error}

        def complete(report):
            self.show_execution(report)
            if candidate and evidence and (Path(evidence) / "NATIVE_EVIDENCE_SHA256_INDEX.json").is_file():
                stamp = Path(evidence) / "NATIVE_EVIDENCE_SHA256_INDEX.json"
                if cli.is_structural(candidate) or Path(candidate).name.startswith(("wb_", "wb11_resume_")):
                    receipt = project.load_json(Path(evidence) / "BATCH_NATIVE_RECEIPT.json")
                    if receipt.get("data_integrity") and (receipt.get("committed_steps") or
                            receipt.get("science") == "NATIVE_STRUCTURE_AND_INDEPENDENT_RST_VERIFIED"):
                        self.open_result(candidate, evidence, sha_file(stamp))

        self.task("正式控制器正在运行。刷新状态可查询实际提交记录", run, complete)

    def run_dialog(self):
        if not self.candidate:
            self.choose_candidate()
        if not self.candidate:
            return
        paths = self.request_paths()
        if paths and messagebox.askyesno("原生单次运行", "使用已签名的求解范围和独立批准启动？", parent=self.root):
            self.submit_native(cli.run_argv(self.candidate, *paths, project_file=self.production_path), self.candidate, paths[-1])

    def resume_dialog(self):
        require(self.candidate is not None, "先选择正式恢复候选或原生运行")
        if self.candidate.name.startswith("wb11_resume_"):
            self.run_dialog()
            return
        if self.candidate.name.startswith("wb_"):
            self.refresh_status()
            return
        if cli.is_structural(self.candidate):
            self.refresh_status()
            return
        state = legacy_cli.resume_plan(self.candidate)
        self.show_execution(state)
        if state.get("signed_resume") and messagebox.askyesno("固定步长纯热恢复", "使用该候选的独立续算批准？", parent=self.root):
            paths = self.request_paths()
            if paths:
                command = (production.launch_argv(self.production_path, self.candidate, *paths) if self.production_path
                           else legacy_cli.resume_argv(self.candidate, *paths))
                self.submit_native(command, self.candidate, paths[-1])

    def open_result(self, candidate, evidence, digest):
        self.candidate, self.native_evidence = Path(candidate).resolve(), Path(evidence).resolve()
        data = result_access.open_native(candidate, evidence, digest)
        self.use_dataset(data)
        return data

    def open_native_dialog(self):
        require(self.candidate is not None, "先选择对应的原生候选")
        path = filedialog.askdirectory(parent=self.root, initialdir=native.smp.RUNS, title="选择原生证据目录")
        if path:
            digest = simpledialog.askstring("原生证据", "独立证据索引 SHA-256", parent=self.root)
            if digest:
                self.open_result(self.candidate, path, digest.strip())

    def select_dataset(self):
        key = next((k for k, label in desktop.DATASETS.items() if self.data_pick.get() == label), None)
        if key:
            self.use_dataset(result_access.Frames(results.open_dataset(key)))

    def thermal(self):
        require(isinstance(self.dataset, result_access.Frames)
                and type(self.dataset.source) is result_access.NativeThermal, "先加载原生热或热–固化结果")
        return self.dataset.source

    def structure_input(self):
        thermal = self.thermal()
        target = self.target("保存结构计划目录", ".json", "STRUCTURAL_PLAN.json")
        if not target:
            return
        folder = target.with_suffix("")
        def complete(data):
            self.prepared_structure = folder
            self.show_execution(data)
        self.task("正在重建凝胶参考和 B̄ 空间对照",
                  lambda: structure.prepare(thermal.candidate, thermal.evidence, thermal.identity, folder, z_children=4), complete)

    def publish_structure_dialog(self):
        path = self.prepared_structure or filedialog.askdirectory(parent=self.root, title="选择已编译结构事件目录")
        if path:
            def complete(root):
                self.candidate = root
                self.native_evidence = None
                self.show_execution(project.load_json(root / "SINGLE_RUN_REQUEST.json"))
            self.task("正在封装原生结构候选及引用哈希", lambda: structure.publish(path), complete)

    def replay_dialog(self):
        thermal = self.thermal()
        choices = [step for step in thermal.model.checkpoints if step < thermal.count]
        require(choices, "当前归档缺少可用于恢复对照的中间检查点")
        step = simpledialog.askinteger("变步长恢复证据", f"选择已独立回读的步 {choices}", initialvalue=choices[-1], parent=self.root)
        if step is not None:
            target = self.target("保存联合状态回放", ".json", "JOINT_CHECKPOINT_REPLAY.json")
            if target:
                self.task("正在从正式检查点独立回放", lambda: recovery.offline_replay(thermal, step, target), self.report_research)

    def continuation_dialog(self):
        thermal = self.thermal()
        allowable = [step for step in thermal.model.checkpoints if step < thermal.count]
        require(allowable, "没有可用于原生恢复对照的中间检查点")
        first = simpledialog.askinteger("恢复检查点", f"选择正式检查点 {allowable}", initialvalue=allowable[-1],parent=self.root)
        if first is None:
            return
        require(first in allowable, "选择经过原生独立回读及联合提交的步骤")
        last = simpledialog.askinteger("同线程重叠对照", "输入对照的末步", initialvalue=min(first+6,thermal.count),
                                       minvalue=first+1,maxvalue=min(first+12,thermal.count),parent=self.root)
        if last:
            def complete(root):
                self.candidate = root
                self.native_evidence = None
                self.show_execution(project.load_json(root/"SINGLE_RUN_REQUEST.json"))
            self.task("正在绑定真实检查点与重叠步", lambda: continuation.publish(thermal,first,last),complete)

    def probe(self):
        field,_ = self.field_selection()
        frame = self.frame
        self.frame = result_access.field_provenance(frame,field)
        try:
            return super().probe()
        finally:
            self.frame = frame

    def export_dialog(self):
        field,_ = self.field_selection()
        frame = self.frame
        self.frame = result_access.field_provenance(frame,field)
        try:
            return super().export_dialog()
        finally:
            self.frame = frame

    def export_probe(self):
        field,material = self.field_selection()
        anchor = self.probe()
        value = simpledialog.askstring("固定材料点历程", "第一事件、末事件、步距",
                                       initialvalue=f"1,{self.dataset.count},1",parent=self.root)
        if not value:
            return
        first,last,stride = map(int,value.split(","))
        require(1<=first<=last<=self.dataset.count and stride>0, "无效的事件区间")
        target = self.target("导出固定实体和积分点的真实历程", ".csv", "fixed_point_history.csv")
        if target:
            source = self.dataset
            def write():
                if source.key not in desktop.DATASETS:
                    return result_access.write_fixed_probe(result_access.Frames(source.source),field,range(first-1,last,stride),anchor,target,material)
                separate = result_access.Frames(results.open_dataset(source.key))
                try:
                    return result_access.write_fixed_probe(separate,field,range(first-1,last,stride),anchor,target,material)
                finally:
                    separate.close()
            self.task("正在读取固定实体历程，未出生的事件保留为空",write,lambda p:self.status.set(f"已导出 {p}"))

    def robot_dialog(self):
        src = filedialog.askopenfilename(parent=self.root, title="选择作者 XYZCF 机械臂路径",
                                         filetypes=[("机械臂原件", "*.txt")])
        if src:
            self.robot_path = Path(src)
            data = robot.parse(self.robot_path)
            facts = robot.preview(data)
            rows = facts["proposed_segments"]
            figure = self.path_chart.fig
            figure.clear()
            axis = figure.add_subplot(111, projection="3d")
            for plane in sorted({r["plane"] for r in rows if r["plane"] is not None}):
                items = [r for r in rows if r["plane"] == plane]
                xyz = np.asarray([items[0]["start_wobj_m"], *[r["end_wobj_m"] for r in items]]) * 1000
                axis.plot(*xyz.T, label=f"程序平面 {plane}", linewidth=0.6)
            for row in rows:
                if row["plane"] is None:
                    axis.plot(*(np.asarray([row["start_wobj_m"], row["end_wobj_m"]]) * 1000).T,
                              linestyle=":", linewidth=1, color="#263F55")
            axis.set(xlabel="U1 X (mm)", ylabel="U1 Y (mm)", zlabel="U1 Z (mm)")
            axis.legend(loc="upper right", fontsize=8)
            self.path_chart.canvas.draw()
            desktop.replace_rows(self.route_table, [(i, (i, "Wobj 平面", i, f"Z {z} mm", "未确认 F 单位", ""))
                                                  for i,z in enumerate(facts["plane_levels_Z_mm"], 1)])
            self.tabs.select(self.pages["path"])
            self.status.set(f"{facts['targets']} 个目标点 · F 单位及沉积区段待确认")
            return facts

    def apply_robot_profile(self):
        require(self.robot_path is not None and self.production_path is None and "archive" not in self.doc,
                "先在用户项目预览原始 XYZCF 路径")
        name = filedialog.askopenfilename(parent=self.root, title="选择已审核的坐标和工艺映射", filetypes=[("已审核映射", "*.json")])
        if name:
            path = robot.standard_events(robot.parse(self.robot_path), project.load_json(name))
            self.edit_form()
            self.doc["path"] = path
            self.compiled = None
            self.status.set("已读取逐段工艺映射。运行路径编译可核查材料占据与出生。")
            return self.preview()

    def source_dialog(self):
        require(self.production_path is None and "archive" not in self.doc, "冻结生产材料和热源通过原项目引用")
        doc = self.edit_form()
        updated = desktop.edit_json(self.root, "打印头和独立热源", doc.get("laser_system", sources.EXAMPLE))
        if updated is not None:
            trial = deepcopy(doc)
            trial["laser_system"] = updated
            sources.compile_document(trial, self.path.parent if self.path else desktop.LIBRARY)
            self.doc = trial
            self.preview()

    def scan_dialog(self):
        require(self.production_path is None, "工况复制使用可编辑的小型项目")
        path = self.saved_for_build()
        name = filedialog.askopenfilename(parent=self.root, title="选择参数工况 JSON", filetypes=[("工况表", "*.json")])
        if name:
            target = self.target("工况输出目录", ".json", "SCAN.json")
            if target:
                specs = project.load_json(name)
                self.task("正在生成独立项目、检查物理时钟并规划结果路径",
                          lambda: research.scan(path, specs, target.with_suffix("")), self.report_research)

    def compare_dialog(self):
        data = []
        for key in cli.ARCHIVES[:4]:
            archive = results.open_dataset(key)
            try:
                data.append(research.summarize_history(archive))
            finally:
                archive.close()
        self.report_research(data)

    def table_dialog(self):
        require(self.production_path is None and "archive" not in self.doc and "file" not in self.active_card,
                "把材料卡复制进可编辑研究项目后再改表")
        kind = simpledialog.askstring("材料属性表", "输入 thermal 或 elastic", initialvalue="thermal", parent=self.root)
        if kind:
            material_table(self, self.active_card, kind.strip().lower())

    def material_version(self):
        require("file" not in self.active_card, "请先导入或复制材料卡")
        target = self.target("保存独立材料卡版本", ".json", "material_revision.json")
        if target:
            change = simpledialog.askstring("材料版本", "说明调整和数据来源", parent=self.root)
            if change:
                self.report_research(materials.publish_version(self.active_card, target, change=change, purpose=self.doc["case_class"]))


def material_table(app, card, kind):
    require(kind in {"thermal", "elastic"}, "选择热属性表或温度–固化刚度表")
    from ansys_simulation_agent.apdl_workbench.stages import card_entry
    base = card["thermal"] if kind == "thermal" else card_entry(card, False)
    if kind == "thermal":
        order = ("T", *materials.FIELDS)
        rows = [{"T": r["temperature_K"], **{k:r[k] for k in materials.FIELDS}} for r in base.get("temperature_table", [])]
    else:
        order = ("T", "alpha", "E", "nu") if base["symmetry"] == "isotropic" else ("T", "alpha", "E_xyz", "G12_23_13", "nu12_23_13")
        internal = ("E_Pa", "nu") if base["symmetry"] == "isotropic" else ("E_xyz_Pa", "G12_23_13_Pa", "nu12_23_13")
        rows = [{"T": t, "alpha": a, **dict(zip(order[2:], item.values(), strict=True))}
                for t, a, item in ((t, a, {k: base["elastic"][i * len(base["elastic_alpha"]) + j][k] for k in internal})
                                   for i,t in enumerate(base["elastic_temperature_K"]) for j,a in enumerate(base["elastic_alpha"]))]
    dlg = tk.Toplevel(app.root)
    dlg.title(f"{card['name']} · {'热属性' if kind == 'thermal' else '弹性'}")
    dlg.geometry("910x420")
    panel = ttk.Frame(dlg, padding=12)
    panel.pack(fill="both", expand=True)
    units = ttk.Frame(panel)
    units.pack(fill="x")
    temperature = tk.StringVar(value="K")
    modulus = tk.StringVar(value="Pa")
    ttk.Label(units, text="输入温度").pack(side="left")
    ttk.Combobox(units, textvariable=temperature, values=("K", "C"), width=6, state="readonly").pack(side="left", padx=5)
    if kind == "elastic":
        ttk.Label(units, text="刚度单位").pack(side="left")
        ttk.Combobox(units, textvariable=modulus, values=("Pa", "MPa", "GPa"), width=6, state="readonly").pack(side="left", padx=5)
    table = desktop.tree(panel, {k: (k,130) for k in order}, 11)

    def refresh():
        import json
        desktop.replace_rows(table, [(i, [json.dumps(row[k]) for k in order]) for i,row in enumerate(rows)])

    def edit(index):
        initial = rows[index] if index is not None else dict.fromkeys(order, 0)
        row = desktop.edit_json(dlg, "编辑属性表行", initial)
        if row is None:
            return
        require(set(row) == set(order), "这一行须保留表格列")
        if index is None:
            rows.append(row)
        else:
            rows[index] = row
        refresh()

    def selection():
        picked = table.selection()
        require(picked, "请先选择一行")
        return int(picked[0])

    def apply():
        if kind == "thermal":
            tab = materials.thermal_table(rows, temperature.get())
            bounds = [tab[0]["temperature_K"],tab[-1]["temperature_K"]]
            require(bounds[0] <= base["birth_K"] <= bounds[1], "材料出生温度超出属性表")
            card["thermal"] = base | {"temperature_table": tab, "valid_T_K": bounds}
        else:
            card["mechanical"] = materials.elasticity_table(card, rows, temperature_unit=temperature.get(), modulus_unit=modulus.get())
        app.material_fields()
        app.status.set("材料属性表已写到项目内存。保存项目或材料版本可保留修改。")
        dlg.destroy()

    bar = ttk.Frame(panel)
    bar.pack(fill="x")
    def delete_row():
        rows.pop(selection())
        refresh()
    for text, handler in (("添加行", lambda:edit(None)), ("编辑选中", lambda:edit(selection())),
                          ("删除选中", delete_row), ("检查并应用", apply)):
        app.button(bar, text, handler, text == "检查并应用")
    table.bind("<Double-1>", lambda _:app.safe(lambda:edit(selection())))
    refresh()


def launch(path=None):
    desktop.chart_runtime()
    root = tk.Tk()
    app = Workbench(root)
    if path:
        app.open(path)
    root.mainloop()
