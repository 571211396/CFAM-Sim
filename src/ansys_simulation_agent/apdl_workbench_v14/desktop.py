"""V1.4 operations on the stable Workbench geometry and result controls."""

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from uuid import uuid4

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_workbench import desktop as base, native, project
from ansys_simulation_agent.apdl_workbench_v12 import apdl_post, laser_editor, laser_preview, laser_study, laser_workflow
from ansys_simulation_agent.apdl_workbench_v12 import desktop as earlier
from ansys_simulation_agent.apdl_workbench_v13 import desktop as stable, editor, production_model, recipe, retention

from . import (
    VERSION, analysis, continuation, material_tables, model, native_data, radiation_revision,
    registry, release, structure, structure_production, thermal_publication,
)


class SubstrateEditor(editor.Editor):
    cooling = "底面独立对流散热"

    def __init__(self,*args):
        super().__init__(*args)
        labels = [self.cooling if title==editor.BOTTOM["CONVECTION"] else title for title in editor.BOTTOM.values()]
        self.base.controls["bottom"].configure(values=labels)
        if self.base.values["bottom"].get()==editor.BOTTOM["CONVECTION"]:
            self.base.values["bottom"].set(self.cooling)
        self.bottom_changed()

    def bottom_changed(self):
        separate = self.base.values["bottom"].get() in {self.cooling,editor.BOTTOM["CONVECTION"]}
        for key in ("film","ambient"):
            self.base.controls[key].configure(state="normal" if separate else "disabled")

    def draft(self):
        selection = self.base.values["bottom"]
        if selection.get()!=self.cooling:
            return super().draft()
        selection.set(editor.BOTTOM["CONVECTION"])
        try:
            return super().draft()
        finally:
            selection.set(self.cooling)


class Workbench(stable.Workbench):
    def __init__(self,root):
        super().__init__(root)
        root.title(f"CFAM-Sim  |  连续纤维增材制造多物理场仿真平台   {VERSION}")
        for label in root.winfo_children()[0].winfo_children():
            if label.cget("text")==f"V{stable.VERSION}":
                label.configure(text=f"V{VERSION}")

    def next_project(self):
        return self.doc is not None and self.doc.get("workbench_thermal_engine")=="V14"

    def next_result(self):
        return isinstance(self.dataset,(native_data.Dataset,structure.Dataset))

    def draw_current(self):
        stats = super().draw_current()
        if self.next_result() and self.dataset.structural:
            policy = self.dataset.release.get("free_edge_assessment_policy",{})
            if policy.get("raw_global_peak_status")=="NOT_SPATIALLY_CONVERGED":
                self.event_label.set(self.event_label.get()+"\n\n自由边应力峰值网格未收敛。"
                    "\n应力采用预定固定点和物理区域评价。\n位移和曲率按整体量核验。")
        return stats

    def research_page(self):
        super().research_page()
        row = ttk.LabelFrame(self.pages["research"],text="基板多物理场",padding=8)
        row.pack(fill="x",pady=(6,0))
        for text,action in (("导入 CSV / Excel 材料表",self.import_material_table),
                            ("辐射散热",self.radiation_dialog),("发布续算申请",self.resume_request),
                            ("导出固定点历程",self.history_dialog)):
            self.button(row,text,action)
        self.button(row,"将 V1.3 项目另存为 V1.4",self.adopt)

    def new_project(self,identifier,title=None):
        self.clear_project_context()
        self.load_doc(model.new_project(identifier,title))
        self.tabs.select(self.pages["project"])
        return self.doc

    def load_doc(self,doc,path=None):
        if doc.get("workbench_thermal_engine")!="V14":
            return super().load_doc(doc,path)
        directory = Path(path).parent if path else base.LIBRARY
        compiled = model.compile_document(doc,directory)
        earlier.Workbench.load_doc(self,compiled.doc,path)
        self.form_widgets["initial"].configure(state="disabled")
        self.backend_selector.configure(state="disabled")
        self.substrate_cache = ((project.identity(self.doc),directory),compiled)
        base.replace_rows(self.route_table,[])
        self.route_table.heading("power",text="实际加载均值 W")
        self.update_scope(compiled)
        if path:
            self.candidate = registry.latest(path)
            if self.candidate:
                self.run_overview.set(self.candidate.name)

    def adopt(self):
        require(self.parameterized() and not self.next_project(),"请选择可编辑的 V1.3 基板项目")
        target = self.choose_save(".apdl.json",self.doc["project_id"]+"_v14.apdl.json",[("Workbench 项目","*.apdl.json")])
        if target:
            name = simpledialog.askstring("另存项目","ASCII 项目 ID",initialvalue=self.doc["project_id"][:32]+"_v14",parent=self.root)
            if name:
                doc = project.copy_project(self.edit_form(),name)
                doc["workbench_thermal_engine"] = "V14"
                doc["solver"]["thermal_channel"] = "PRODUCTION"
                saved = production_model.DEFAULTS.copy() if self.doc["solver"].get("thermal_channel")!="PRODUCTION" else self.doc["resources"]
                doc["resources"] = saved
                self.open(project.save_project(target,model.compile_document(doc,self.path.parent if self.path else base.LIBRARY).doc))

    def mode_changed(self):
        if not self.next_project():
            return super().mode_changed()
        selection = self.form["mode"].get()
        if selection in project.STRUCTURE_MODES:
            message = "发布后先求解热学阶段。结构事件使用正式提交且安全关闭的热史。"
        else:
            message = "基板生产通道逐步核验。启动求解需要实际授权。"
        self.mode_info.set(message)

    def current_substrate(self):
        if not self.next_project():
            return super().current_substrate()
        doc = self.edit_form()
        directory = self.path.parent if self.path else base.LIBRARY
        key = project.identity(doc),directory
        if self.substrate_cache is None or self.substrate_cache[0]!=key:
            self.substrate_cache = key,model.compile_document(doc,directory)
        return self.substrate_cache[1]

    def edit_compiled(self, original, directory, form, draft, *, render=False):
        identity = project.identity(original)
        def done(compiled):
            if form.window.winfo_exists():
                require(project.identity(self.edit_form())==identity,"项目在编辑期间发生变化")
                self.applied(compiled,directory)
                form.window.destroy()
                if render:
                    self.render_activity(compiled.process)
                    self.text(self.project_text,thermal_publication.plan(compiled))
        self.task("正在校验并编译项目",lambda:model.compile_document(draft,directory),done)

    def recipe_dialog(self):
        if not self.next_project():
            return super().recipe_dialog()
        original = self.edit_form()
        directory = self.path.parent if self.path else base.LIBRARY
        form = SubstrateEditor(self.root,original,directory,
                             lambda form,draft:self.edit_compiled(original,directory,form,draft,render=True))
        return form

    def laser_study_dialog(self):
        if not self.next_project():
            return super().laser_study_dialog()
        compiled = self.current_substrate()
        directory = compiled.model.directory

        def preview(dialog,trial):
            self.task("正在编译光束工况",lambda:model.compile_document(trial,directory),
                lambda ready:laser_preview.open_dialog(dialog.window,laser_preview.CompiledPreview(ready.process,ready.doc["laser"])))

        def save(dialog,specs,target):
            def build_variants():
                root = project.output_directory(target)
                root.mkdir(parents=True,exist_ok=False)
                source = native.snapshot(compiled.model)
                base_path = project.save_project(root/"BASE_PROJECT.apdl.json",source)
                rows = []
                for spec in specs:
                    variant = laser_workflow.variant(source,spec)
                    candidate = model.compile_document(variant,root)
                    p = project.save_project(root/variant["project_id"]/(variant["project_id"]+".apdl.json"),candidate.doc)
                    rows.append({"name":spec["name"],"project":str(p),"parameters":spec,
                                 "status":"OFFLINE_SUBSTRATE_PROCESS_COMPILED","source_integrals":candidate.laser_totals})
                report = {"base":str(base_path),"cases":rows,"native_starts":0}
                project.write_exclusive(root/"SCAN_PLAN.json",report)
                return report

            self.task("正在保存新工况及热源积分",build_variants,lambda report:dialog.saved(report))
        return laser_study.LaserStudy(self.root,compiled.doc,preview,save,self.open)

    def source_dialog(self):
        if not self.next_project():
            return super().source_dialog()
        original = self.edit_form()
        compiled = self.current_substrate()
        directory = compiled.model.directory

        def action(form,draft,apply):
            if apply:
                self.edit_compiled(original,directory,form,draft)
            else:
                self.task("按生产模型预览逐束加载",lambda:model.compile_document(draft,directory),
                          lambda c:laser_preview.open_dialog(form.window,laser_preview.CompiledPreview(c.process,c.doc["laser"])))
        form = laser_editor.LaserEditor(self.root,compiled.doc,directory,action)
        for widget in form.window.winfo_children():
            self.disable_head_material_override(widget,str(form.use_head_materials))
        return form

    def import_material_table(self):
        require(self.next_project(),"先打开 V1.4 基板项目")
        path = filedialog.askopenfilename(parent=self.root,title="选择材料属性表",
                                           filetypes=[("CSV / Excel","*.csv *.xlsx")])
        if not path:
            return
        mid = simpledialog.askinteger("材料编号","输入项目材料编号",parent=self.root,minvalue=1)
        if mid is None:
            return
        sheet = None
        if Path(path).suffix.lower()==".xlsx":
            sheet = simpledialog.askstring("Excel 材料表","输入工作表名。单工作表可留空。",parent=self.root)
            if sheet is None:
                return
        pure = self.form["mode"].get()=="DEPOSITION_THERMAL"
        volume = pure and messagebox.askyesno("密度表质量基准",
            "表中是否包含经确认的固定体积有效温变密度？纯比热或导热表请选择否。",parent=self.root)
        doc = self.edit_form()
        directory = self.path.parent if self.path else base.LIBRARY

        def done(compiled):
            self.applied(compiled,directory)
            self.populate_cards()
            self.text(self.project_text,thermal_publication.plan(compiled))
        self.task("核对温区、表格单位及材料身份",lambda:model.compile_document(
            material_tables.with_table(doc,directory,mid,path,sheet=sheet or None,effective_density=volume),directory),done)

    def radiation_dialog(self):
        require(self.next_project(),"先打开 V1.4 基板项目")
        doc = self.edit_form()
        old = doc["boundaries"].get("radiation",{})
        initial = f"{old['emissivity']}, {old['environment_K']-273.15:.6g}" if old.get("enabled") else "关闭"
        typed = simpledialog.askstring("表面辐射散热","输入发射率、辐射环境温度（℃），或输入“关闭”。",
                                       initialvalue=initial,parent=self.root)
        if typed is None:
            return
        draft = deepcopy(doc)
        definitions = {"enabled":False}
        if typed.strip()!="关闭":
            emissivity,ambient = (float(part.strip()) for part in typed.replace("，",",").split(","))
            definitions = {"enabled":True,"emissivity":emissivity,"environment_K":ambient+273.15}
        draft["boundaries"]["radiation"] = definitions
        directory = self.path.parent if self.path else base.LIBRARY
        self.task("校验辐射温区及边界载荷",lambda:model.compile_document(draft,directory),
                  lambda compiled:self.applied(compiled,directory))

    def validate(self):
        if not self.next_project():
            return super().validate()
        summary = thermal_publication.plan(self.current_substrate())
        self.text(self.project_text,summary)
        return summary

    def estimate(self):
        if not self.next_project():
            return super().estimate()
        compiled = self.current_substrate()
        m = compiled.model
        budget = release.budget(m,production_model.compiled_decks(m))
        return self.show_execution(thermal_publication.plan(compiled)|{"resource_estimate":budget,"disk":retention.disk_warning(budget,m.resources)})

    def production_settings(self):
        if not self.next_project():
            return super().production_settings()
        doc = self.edit_form()
        current = doc["resources"]
        value = simpledialog.askstring("生产资源","填写 SMP 线程数、墙钟秒数、工作数据 GiB、Job RSS GiB。",
            initialvalue=", ".join(str(current[k]) for k in ("threads","wall_seconds","working_GiB","rss_GiB")),parent=self.root)
        if value:
            threads,wall,disk,rss = (part.strip() for part in value.replace("，",",").split(","))
            draft = deepcopy(doc)
            draft["resources"] = {"threads":int(threads),"wall_seconds":int(wall),"working_GiB":float(disk),"rss_GiB":float(rss)}
            directory = self.path.parent if self.path else base.LIBRARY
            self.applied(model.compile_document(draft,directory),directory)

    def build(self):
        if not self.next_project():
            return super().build()
        path = self.saved_for_build()
        target = path.parent/f"v14_build_{self.doc['project_id']}_{uuid4().hex[:8]}"
        self.task("正在编译真实 APDL 输入",lambda:thermal_publication.build(path,target),self.show_execution)

    def publish(self):
        if not self.next_project():
            return super().publish()
        path = self.saved_for_build()

        def prepare():
            candidate = thermal_publication.publish(path)
            registry.associate(path,candidate)
            return candidate
        self.task("正在计算稀疏独立参考并签封候选",prepare,self.set_candidate)

    def thermal_stage(self):
        if not self.next_project():
            return super().thermal_stage()
        self.publish()

    def set_candidate(self,root):
        self.candidate = root
        self.run_overview.set(root.name)
        self.show_execution(project.load_json(root/"SINGLE_RUN_REQUEST.json"))

    def refresh_status(self):
        if self.candidate is None or registry.channel(self.candidate) is None:
            return super().refresh_status()
        state = registry.status(self.candidate)
        self.run_overview.set(f"{state['engineering']} · POST {state['committed_steps']}")
        self.show_execution(state)
        return state

    def run_dialog(self):
        if not self.candidate and self.path and self.next_project():
            self.candidate = registry.latest(self.path)
        if not self.candidate:
            self.choose_candidate()
        if self.candidate is None or registry.channel(self.candidate) is None:
            return super().run_dialog()
        require(self.livesolver is None or self.livesolver.poll() is not None,"工作台已存在控制器")
        root = self.candidate
        from ansys_simulation_agent.consent import confirm
        selected = confirm(root, parent=self.root)
        if selected:
            def done(report):
                self.show_execution(report)
                if report.get("index_sha256"):
                    self.open_native_dialog()
            self.task("核对本机确认并运行已签原生控制器",lambda:registry.run(root,Path(selected),
                      process_started=lambda process:setattr(self,"livesolver",process)),done)

    def open_native_dialog(self):
        if not self.candidate or registry.channel(self.candidate) is None:
            return super().open_native_dialog()
        candidate = self.candidate
        self.task("正在核对真实原生提交链",lambda:registry.open_result(candidate),self.use_dataset)

    def publish_structure_dialog(self):
        if not isinstance(self.dataset,native_data.Dataset):
            return super().publish_structure_dialog()
        self.structure_input()

    def structure_input(self):
        if not isinstance(self.dataset,native_data.Dataset):
            return super().structure_input()
        dataset = self.dataset
        choice = simpledialog.askstring("结构事件",
            "填写要输出的物理步（逗号分隔）。留空自动取打印中段、结束及冷却代表态。符合条件的释放事件自动加入。",parent=self.root)
        if choice is None:
            return
        steps = [int(item.strip()) for item in choice.replace("，",",").split(",")] if choice.strip() else None
        allowed = structure.THICKNESS_SUBDIVISIONS
        selection = simpledialog.askstring("结构子单元", "留空自动选择。也可指定厚向子划分 2、4、8、16 或 32。",
                                           parent=self.root)
        if selection is None:
            return
        z_children = int(selection.strip()) if selection.strip() else None
        require(z_children is None or z_children in allowed,"请选择 2、4、8、16 或 32 个厚向子划分")
        path = self.path

        def prepare():
            candidate = structure_production.publish(dataset,steps=steps,z_children=z_children)
            if path and registry.latest(path) == dataset.candidate:
                registry.associate(path,candidate)
            return candidate

        self.task("由已提交状态跟踪出生及参考构形",prepare,self.set_candidate)

    def resume_request(self):
        source = self.dataset
        require(isinstance(source,native_data.Dataset) and registry.channel(source.candidate) in (release,radiation_revision),
                "打开原始热阶段运行的正式检查点")
        point = simpledialog.askinteger("联合续算检查点","输入已提交且保留原生 DB/RTH 的物理步号",
                                        parent=self.root,minvalue=1,maxvalue=source.count)
        if not point:
            return
        stop = simpledialog.askinteger("联合续算终点","填写最后一个物理增量",
                                       parent=self.root,minvalue=point+1,maxvalue=source.model.steps)
        if stop:
            pressure = None
            if source.count<source.model.steps:
                pressure = filedialog.askopenfilename(parent=self.root,title="选择资源采样压力核验 JSON")
                if not pressure:
                    return
            self.task("核对检查点和新续算范围",lambda:continuation.publish(source.candidate,source.evidence,
                source.identity,point,stop,pressure),self.set_candidate)

    def history_dialog(self):
        require(self.next_result(),"先打开已提交的 V1.4 结果")
        dataset = self.dataset
        text = simpledialog.askstring("固定材料点","填写全局 XYZ（mm），可选第四项温度持续时间阈值（K）。",
                                      initialvalue="0, 0, 0",parent=self.root)
        if not text:
            return
        values = [float(part.strip()) for part in text.replace("，",",").split(",")]
        require(len(values) in {3,4},"请输入 XYZ 和可选阈值")
        path = filedialog.asksaveasfilename(parent=self.root,defaultextension=".xlsx",
            filetypes=[("Excel 工作簿","*.xlsx"),("CSV 数据","*.csv"),("PNG 图","*.png"),("PDF 图","*.pdf")])
        if path:
            array = [value/1000 for value in values[:3]]
            self.task("沿正式物理时间轴提取固定点及表面结果",lambda:analysis.export(
                analysis.history(dataset,array,threshold=values[3] if len(values)==4 else None),Path(path)),
                lambda output:self.status.set(str(output)))

    def apdl_origin(self):
        if self.next_result():
            return {"candidate":str(self.dataset.candidate),"evidence":str(self.dataset.evidence)}
        return super().apdl_origin()

    def apdl_selection(self):
        origin,step,options = super().apdl_selection()
        if self.next_result():
            options["style"] = analysis.AutoFitStyle(**asdict(options["style"]))
        return origin,step,options

    def apdl_find_frame(self):
        if not self.next_result():
            return super().apdl_find_frame()
        seq = analysis.NativeSequence(self.dataset)
        asked = simpledialog.askstring("定位原生结果","输入精确物理时间（s）或完整事件 ID",parent=self.root)
        if asked:
            selected = asked.strip()
            step = (apdl_post.chosen_step(seq,event=selected) if any(row["event"]==selected for row in seq.rows)
                    else apdl_post.chosen_step(seq,when=selected))
            self.frame_index.set(str(step))
            self.show_frame()

    def apdl_export_dialog(self):
        if not self.next_result():
            return super().apdl_export_dialog()
        _,step,style = self.apdl_selection()
        where = filedialog.askdirectory(parent=self.root,title="选择 工作区所在卷原生结果包保存位置")
        if where:
            destination = Path(where)/f"apdl_frame_{step:04d}_{uuid4().hex[:8]}"
            seq = analysis.NativeSequence(self.dataset)
            self.task("正在核对并导出 APDL 结果副本",lambda:apdl_post.export(seq,step,destination,**style),self.show_execution)

    def apdl_open_dialog(self):
        if not self.next_result():
            return super().apdl_open_dialog()
        _,step,style = self.apdl_selection()
        seq = analysis.NativeSequence(self.dataset)

        def interactive():
            opened = apdl_post.launch(seq,step,**style)
            apdl_post.ready(opened)
            return opened["work"]
        self.task("正在打开只含后处理命令的 APDL 副本",interactive,
                  lambda location:self.status.set(f"APDL 已载入结果 · 使用 WBVIEW 显示 · {location}"))

    def clean_test_dialog(self):
        if self.candidate is None or registry.channel(self.candidate) is None:
            return super().clean_test_dialog()
        root = self.candidate
        kept = simpledialog.askstring("精简测试运行",
            "先导出需要保留的原生出图包。此处填写要保留的检查点步号，逗号分隔。",parent=self.root)
        if kept is None:
            return
        keep = [int(value.strip()) for value in kept.split(",") if value.strip()]
        preview = registry.clean_test(root,keep=keep)
        if messagebox.askyesno("精简已验收测试结果",f"确认退役 {preview['files_selected']} 份可清理文件？",parent=self.root):
            self.release_dataset()
            self.task("正在核对依赖并清理测试文件",lambda:registry.clean_test(root,keep=keep,apply=True),self.show_execution)


def launch(path=None):
    base.chart_runtime()
    root = tk.Tk()
    app = Workbench(root)
    if path:
        app.open(path)
    root.mainloop()
