"""The parameterized default project on the existing desktop Workbench."""

import math
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from uuid import uuid4

from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file
from ansys_simulation_agent.apdl_platform_phase6 import native_release
from ansys_simulation_agent.apdl_workbench import desktop as base, project, stages
from ansys_simulation_agent.apdl_workbench_v12 import apdl_post, laser_editor, laser_preview, laser_study, laser_workflow
from ansys_simulation_agent.apdl_workbench_v12 import desktop as previous

from . import VERSION, demos, editor, post, production_view, recipe, result_cleanup, retention, thermal_tracks as thermal, track_release as release, workflow


def save_laser_study(doc,directory,specs,target):
    require(len(specs)==len({s["name"] for s in specs}) and 1<=len(specs)<=50,"工况名称须唯一")
    source = laser_workflow.source_pinned_inputs(doc,directory)
    root = project.output_directory(target)
    root.mkdir(parents=True,exist_ok=False)
    origin = root/"BASE_PROJECT.apdl.json"
    project.write_exclusive(origin,source)
    pin = sha_file(origin)
    cases = []
    for spec in specs:
        row = {"name":spec["name"],"parameters":spec}
        variant = laser_workflow.variant(source,spec)
        variant["scan_provenance"] = {"base":str(origin),"sha256":pin,"parameters":spec}
        try:
            compiled = thermal.compile_document(variant,root)
        except (TypeError,ValueError,KeyError) as error:
            row.update(status="BLOCKED_CONFIGURATION",detail=str(error))
        else:
            destination = root/variant["project_id"]/(variant["project_id"]+".apdl.json")
            project.write_exclusive(destination,compiled.doc)
            plan = destination.parent/"PLAN.json"
            project.write_exclusive(plan,thermal.plan(compiled))
            row.update(status="OFFLINE_SUBSTRATE_PROCESS_COMPILED",project=str(destination),plan=str(plan),
                       project_sha256=sha_file(destination),source_integrals=compiled.laser_totals)
        cases.append(row)
    report = {"schema":laser_workflow.STUDY,"base":str(origin),"base_sha256":pin,"cases":cases,"native_starts":0}
    project.write_exclusive(root/"SCAN_PLAN.json",report)
    return report


class Workbench(previous.Workbench):
    def __init__(self,root):
        self.substrate_cache = None
        super().__init__(root)
        root.title(f"APDL 科研工作台 {VERSION}")
        for widget in root.winfo_children()[0].winfo_children():
            if widget.cget("text")==f"V{previous.VERSION}":
                widget.configure(text=f"V{VERSION}")
            if widget.cget("text") in {"单道双激光示例","热–固化示例"}:
                name = "single_track" if widget.cget("text")=="单道双激光示例" else "coupled"
                widget.configure(text={"single_track":"单道双激光示例","coupled":"热–固化示例"}[name],
                                 command=lambda name=name:self.safe(lambda:self.open(base.PROJECT/"examples"/(name+".apdl.json"))))
        self.new_project("substrate_single_track")

    def open_sample(self,key):
        self.use_dataset(demos.Dataset(key))
        self.data_box.configure(values=tuple(spec[0] for spec in demos.SAMPLES.values()))
        self.data_pick.set(demos.SAMPLES[key][0])
        self.status.set("已载入保留的代表性原生样帧")

    def select_dataset(self):
        key = next((k for k,spec in demos.SAMPLES.items() if spec[0]==self.data_pick.get()),None)
        if key:
            self.open_sample(key)
        elif self.data_pick.get() in base.DATASETS.values():
            self.status.set("请打开自己的本地候选与结果。")

    def apdl_origin(self):
        if isinstance(self.dataset,demos.Dataset):
            return {"archive":self.dataset.key}
        return super().apdl_origin()

    def open(self,path):
        document = project.load_json(path)
        if "archive" in document:
            raise ValueError("历史版本的私有归档不随公开版分发。请选择本机项目。")
        return super().open(path)

    def parameterized(self):
        return bool(self.doc and recipe.KEY in self.doc)

    def project_page(self):
        super().project_page()
        page = self.pages["project"]
        row = ttk.Frame(page)
        row.pack(fill="x",before=self.project_text,pady=(8,0))
        self.button(row,"基板与参数化打印道",self.recipe_dialog,True)
        self.button(row,"新建外部路径项目",self.new_external)

    def execution_page(self):
        super().execution_page()
        bar = ttk.Frame(self.pages["execution"])
        bar.pack(fill="x",before=self.run_text)
        self.button(bar,"清理已结束测试",self.clean_test_dialog)
        self.button(bar,"生产求解设置",self.production_settings)

    def production_settings(self):
        require(self.parameterized(),"先打开基板与参数化打印道项目")
        from .production_model import DEFAULTS

        doc = self.edit_form()
        current = doc["solver"].get("thermal_channel","SMALL")
        default = DEFAULTS | (doc.get("resources",{}) if current=="PRODUCTION" else {})
        entered = simpledialog.askstring("基板求解通道",
            "输入 PRODUCTION | SMP线程 | 墙钟秒数 | 工作GiB | Job RSS GiB，或直接输入 SMALL。\n"
            "生产通道用于常量热物性纯热。其余物理场使用 SMALL。",
            initialvalue=f"PRODUCTION | {default['threads']} | {default['wall_seconds']} | {default['working_GiB']} | {default['rss_GiB']}",
            parent=self.root)
        if entered is None:
            return
        if entered.strip().upper()=="SMALL":
            doc["solver"]["thermal_channel"] = "SMALL"
            doc["resources"] = project.DEFAULT_RESOURCES.copy()
        else:
            channel,threads,wall,disk,rss = (part.strip() for part in entered.split("|"))
            require(channel.upper()=="PRODUCTION","请选择 PRODUCTION 或 SMALL")
            doc["solver"]["thermal_channel"] = "PRODUCTION"
            doc["resources"] = {"threads":int(threads),"wall_seconds":int(wall),
                                "working_GiB":float(disk),"rss_GiB":float(rss)}
        directory = self.path.parent if self.path else base.LIBRARY
        self.task("正在核对通道和资源边界",lambda:thermal.compile_document(doc,directory),
                  lambda compiled:self.applied(compiled,directory))

    def clean_test_dialog(self):
        require(self.candidate is not None and release.follows(self.candidate), "先选择工作台基板测试候选")
        candidate = self.candidate
        directory = filedialog.askdirectory(parent=self.root,title="选择已结束测试的正式原生证据目录")
        if not directory:
            return
        digest = simpledialog.askstring("正式证据索引","输入 NATIVE_EVIDENCE_SHA256_INDEX.json 的独立 SHA-256",parent=self.root)
        if not digest:
            return
        def confirm(plan):
            self.show_execution(plan)
            if plan["files_selected"] and messagebox.askyesno("清理已结束测试",
                    f"删除 {plan['files_selected']} 个测试场数据和检查点，占 {plan['bytes_selected']/1024**3:.3f} GiB？",
                    parent=self.root):
                self.release_dataset()
                self.task("正在核对并清理已结束测试",
                          lambda:result_cleanup.test_run(candidate,directory,digest,apply=True),self.show_execution)
        self.task("正在核对测试模式、关闭证据和可清理文件",
                  lambda:result_cleanup.test_run(candidate,directory,digest),confirm)

    def new_external(self):
        identifier = simpledialog.askstring("新建外部路径项目","项目 ID（ASCII 小写字母、数字或下划线）",parent=self.root)
        if identifier:
            self.clear_project_context()
            return super().new_project(identifier)

    def new_project(self,identifier,title=None):
        self.clear_project_context()
        self.load_doc(workflow.new_project(identifier,title))
        self.tabs.select(self.pages["project"])
        return self.doc

    def clear_project_context(self):
        self.production_path = self.native_evidence = self.prepared_structure = self.robot_path = None

    def load_doc(self,doc,path=None):
        self.substrate_cache = None
        base.replace_rows(self.route_table,[])
        self.route_table.heading("power",text="实际加载均值 W" if recipe.KEY in doc else "有效 W")
        if recipe.KEY not in doc:
            return super().load_doc(doc,path)
        directory = Path(path).parent if path else base.LIBRARY
        compiled = thermal.compile_document(doc,directory)
        super().load_doc(compiled.doc,path)
        self.substrate_cache = ((project.identity(self.doc),directory),compiled)
        self.form_widgets["initial"].configure(state="disabled")
        self.backend_selector.configure(state="disabled")
        self.update_scope(compiled)

    def update_scope(self,compiled):
        counts = [str(row["tracks"]) for row in compiled.doc[recipe.KEY]["layers"]]
        self.project_note.set(f"独立基板 · {len(counts)} 个打印层 · 每层道数 {' / '.join(counts)} · 自动生成路径")
        self.mode_changed()

    def mode_changed(self):
        if not self.parameterized():
            return super().mode_changed()
        mode = self.form["mode"].get()
        if mode in project.STRUCTURE_MODES:
            message = "先生成「顺序分析热学阶段」。已核验的完整热史可生成独立 B̄ 结构输入。"
        elif mode in thermal.NATIVE_MODES:
            message = "使用 Batch-SMP 生产内核。预测需要有来源的材料和独立基准，正式启动需对应候选授权。"
        else:
            message = "基板项目请选择沉积纯热、单向固化、显式热反馈或顺序结构。"
        self.mode_info.set(message)

    def current_substrate(self):
        doc = self.edit_form()
        directory = self.path.parent if self.path else base.LIBRARY
        key = (project.identity(doc),directory)
        if self.substrate_cache is None or self.substrate_cache[0]!=key:
            self.substrate_cache = key,thermal.compile_document(doc,directory)
        return self.substrate_cache[1]

    def applied(self,compiled,directory):
        self.doc = compiled.doc
        self.substrate_cache = ((project.identity(self.doc),directory),compiled)
        self.candidate = None
        self.run_overview.set("待发布")
        temp = f"{compiled.layout.initial-273.15:.9g}"
        self.form["initial"].set(temp)
        self.initial_form["initial"] = temp
        self.sync_laser_fields()
        self.update_scope(compiled)

    def recipe_dialog(self):
        require(self.parameterized(),"请选择基板打印项目，或通过「新建项目」建立一个")
        original = self.edit_form()
        identity = project.identity(original)
        directory = self.path.parent if self.path else base.LIBRARY

        def apply(form,draft):
            def done(compiled):
                if not form.window.winfo_exists():
                    return
                require(self.doc is original and project.identity(self.edit_form())==identity,"项目已更改，请重新打开建模表单")
                self.applied(compiled,directory)
                form.window.destroy()
                self.render_activity(compiled.process)
                self.text(self.project_text,thermal.plan(compiled))
            self.task("正在由实体、打印道和工艺时钟生成预览",lambda:thermal.compile_document(draft,directory),done)

        return editor.Editor(self.root,original,directory,apply)

    def save(self,path):
        if not self.parameterized():
            return super().save(path)
        compiled = self.current_substrate()
        doc = laser_workflow.source_pinned_inputs(compiled.doc,compiled.model.directory)
        self.path = project.save_project(path,doc)
        self.doc = doc
        self.status.set(f"参数化项目已保存 · {self.path.name}")
        return self.path

    def validate(self):
        if not self.parameterized():
            return super().validate()
        compiled = self.current_substrate()
        summary = thermal.plan(compiled)
        self.text(self.project_text,summary)
        self.status.set(f"基板 {summary['substrate_elements']} 单元 · 新生 {summary['new_solids']} 单元 · {summary['physical_steps']} 增量")
        return summary

    def estimate(self):
        if not self.parameterized():
            return super().estimate()
        compiled = self.current_substrate()
        model = compiled.model
        budget = release.resource_plan(model,thermal.decks_for(model),model.rows())
        return self.show_execution(thermal.plan(compiled) | {"resource_estimate":budget,
                                                            "current_disk":retention.disk_warning(budget,model.resources)})

    def apdl_checkpoints(self):
        if not self.parameterized():
            return super().apdl_checkpoints()
        compiled = self.current_substrate()
        saved = retention.policy(compiled.doc,compiled.process)
        initial = " | ".join((saved["profile"],str(saved["every"]),
                              ",".join(map(str,saved["extra_steps"])),",".join(saved["extra_times_s"])))
        text = simpledialog.askstring("原生结果留存",
            "输入模式 TEST 或 RESEARCH | 步距 | 额外步号 | 精确时间 (s)。多项用逗号分隔。",
            initialvalue=initial,parent=self.root)
        if text is None:
            return
        profile, every, steps, times = (part.strip() for part in text.split("|"))
        value = {"profile":profile.upper(),"every":int(every or 0),
                 "steps":[int(n) for n in steps.split(",") if n.strip()],
                 "times_s":[n.strip() for n in times.split(",") if n.strip()]}
        compiled.doc["solver"]["retention"] = value
        planned = retention.policy(compiled.doc,compiled.process)
        self.doc["solver"]["retention"] = value
        self.compilation = self.substrate_cache = None
        self.show_execution(planned)
        self.status.set("已应用原生检查点计划。保存项目后再发布。")

    def thermal_stage(self):
        if not self.parameterized():
            return super().thermal_stage()
        source = self.saved_for_build()
        path = self.choose_save(".apdl.json",self.doc["project_id"]+"_heat.apdl.json",[("Workbench 项目","*.apdl.json")])
        if path:
            return self.open(workflow.thermal_stage(source,path))

    def structure_input(self):
        data = getattr(self.dataset,"source",None)
        if not isinstance(data,post.Dataset):
            return super().structure_input()
        require(data.metadata["structure_input_ready"],"先打开科学通过、工程已安全关闭且声明了结构阶段的热史")
        target = self.target("保存基板结构输入目录",".json","STRUCTURAL_PLAN.json")
        if target:
            self.task("正在从正式热史重建凝胶、出生及 B̄ 结构参考",
                      lambda:stages.prepare_structure(data,target.with_suffix("")),self.show_execution)

    def preview(self):
        if not self.parameterized():
            return super().preview()
        compiled = self.current_substrate()
        self.render_activity(compiled.process)
        return thermal.plan(compiled)

    def render_activity(self,process,*,step=None,layer=None):
        count = super().render_activity(process,step=step,layer=layer)
        if self.parameterized():
            energies = [[] for _ in process.motions]
            for frame in process.intervals:
                energies[frame.motion].append(frame.source_audit["P_FE_applied_total_W"]*float(frame.right_s-frame.left_s))
            powers = (math.fsum(values)/float(m.right_s-m.left_s)
                      for m,values in zip(process.motions,energies,strict=True)
                      if layer is None or not m.track or m.track.layer==layer)
            for row,power in zip(self.route_table.get_children(),powers,strict=True):
                self.route_table.set(row,"power",f"{power:.4g}")
        return count

    def birth_dialog(self):
        if not self.parameterized():
            return super().birth_dialog()
        compiled = self.current_substrate()
        text = simpledialog.askstring("基板和活动域","输入「步号, 打印层」。层留空显示全部，0 为基板。",
                                      initialvalue="0,",parent=self.root)
        if text:
            step, layer = (item.strip() for item in text.split(","))
            step, layer = int(step), int(layer) if layer else None
            require(0<=step<=compiled.model.steps and (layer is None or 0<=layer<=len(compiled.layout.heights)),"无效步号或打印层")
            return self.render_activity(compiled.process,step=step,layer=layer)

    def laser_preview_dialog(self):
        if not self.parameterized():
            return super().laser_preview_dialog()
        compiled = self.current_substrate()
        return laser_preview.open_dialog(self.root,laser_preview.CompiledPreview(compiled.process,compiled.doc["laser"]))

    def source_dialog(self):
        if not self.parameterized():
            return super().source_dialog()
        original = self.edit_form()
        current = self.current_substrate()
        identity = project.identity(original)
        directory = current.model.directory

        def action(form,draft,apply):
            def done(compiled):
                if not form.window.winfo_exists():
                    return
                if apply:
                    require(self.doc is original and project.identity(self.edit_form())==identity,"项目已更改，请重新打开激光编辑器")
                    self.applied(compiled,directory)
                    form.window.destroy()
                    self.status.set("已应用独立光束设置")
                else:
                    laser_preview.open_dialog(form.window,laser_preview.CompiledPreview(compiled.process,compiled.doc["laser"]))
            self.task("正在编译连续喷嘴和逐束受照面",lambda:thermal.compile_document(draft,directory),done)

        form = laser_editor.LaserEditor(self.root,current.doc,directory,action)
        for widget in form.window.winfo_children():
            self.disable_head_material_override(widget,str(form.use_head_materials))
        return form

    def disable_head_material_override(self,control,variable):
        if isinstance(control,ttk.Checkbutton) and str(control.cget("variable"))==variable:
            control.configure(state="disabled")
        for child in control.winfo_children():
            self.disable_head_material_override(child,variable)

    def laser_study_dialog(self):
        if not self.parameterized():
            return super().laser_study_dialog()
        baseline = self.current_substrate()
        directory = baseline.model.directory

        def preview(dialog,trial):
            def done(compiled):
                if dialog.window.winfo_exists():
                    laser_preview.open_dialog(dialog.window,laser_preview.CompiledPreview(compiled.process,compiled.doc["laser"]))
            self.task("正在核对该工况的受照面",lambda:thermal.compile_document(trial,directory),done)

        def save(dialog,specs,target):
            def done(report):
                if dialog.window.winfo_exists():
                    dialog.saved(report)
                self.report_research(report)
            self.task("正在编译光束对照工况",lambda:save_laser_study(baseline.doc,directory,specs,target),done)

        return laser_study.LaserStudy(self.root,baseline.doc,preview,save,self.open)

    def compile_current(self):
        if not self.parameterized():
            return super().compile_current()
        c = self.current_substrate()
        return c.doc,(c.process,c.model,"SPARSE_REFERENCE",c.laser_totals,"OFFLINE_SUBSTRATE_PROCESS_COMPILED")

    def build(self):
        if not self.parameterized():
            return super().build()
        path = self.saved_for_build()
        target = path.parent/f"build_substrate_{self.doc['project_id']}_{project.identity(self.doc)[:10].lower()}"
        self.task("正在生成基板网格和 APDL 文件",lambda:thermal.build(path,target),self.show_execution)

    def publish(self):
        if not self.parameterized():
            return super().publish()
        path = self.saved_for_build()

        def done(root):
            self.candidate = root
            self.run_overview.set("已发布 · 等待独立作者批准")
            self.show_execution(project.load_json(root/"SINGLE_RUN_REQUEST.json"))

        self.task("正在计算独立稀疏参考并发布原生候选",lambda:release.publish(path),done)

    def refresh_status(self):
        if self.candidate and release.follows(self.candidate):
            if production_view.follows(self.candidate):
                from ansys_simulation_agent.apdl_workbench_v11 import recovery

                state = recovery.status(self.candidate)
            else:
                state = release.status(self.candidate)
            self.run_overview.set(f"{state['engineering']} · POST {state['committed_POST']}")
            self.show_execution(state)
            return state
        return super().refresh_status()

    def run_dialog(self):
        if not self.candidate:
            self.choose_candidate()
        if self.candidate and release.follows(self.candidate):
            require(not release.is_retired(self.candidate), "历史测试候选已退役，请重新编译并签名")
            paths = self.request_paths()
            if paths:
                if production_view.follows(self.candidate):
                    from .production_resume import run_argv
                else:
                    run_argv = release.run_argv
                return self.submit_native(run_argv(self.candidate,*paths),self.candidate,paths[-1])
        elif self.candidate:
            return super().run_dialog()

    def open_result(self,candidate,evidence,digest):
        if not release.follows(candidate):
            return super().open_result(candidate,evidence,digest)
        data = production_view.open_run(candidate,evidence,digest)
        return self.bind_substrate_result(data,candidate,evidence,digest)

    def bind_substrate_result(self,data,candidate,evidence,digest):
        self.candidate,self.native_evidence = Path(candidate).resolve(),Path(evidence).resolve()
        self.use_dataset(data)
        self.apdl_result_context = (data,{"candidate":str(self.candidate),"evidence":str(self.native_evidence),"index":digest})
        return data

    def apdl_open_dialog(self):
        origin,step,options = self.apdl_selection()
        def show():
            with production_view.sequence(**origin) as seq:
                session = apdl_post.launch(seq,step,**options)
                apdl_post.ready(session)
                return session["work"]
        self.task("正在核对原生副本并打开 APDL",show,lambda work:self.status.set(f"APDL 已载入。使用 WBVIEW 出图 · {work}"))

    def apdl_export_dialog(self):
        origin,step,options = self.apdl_selection()
        parent = filedialog.askdirectory(parent=self.root,title="选择 工作区所在卷结果包保存位置",initialdir=base.WORKBENCH)
        if not parent:
            return
        target = Path(parent)/f"apdl_post_frame_{step:04d}_{uuid4().hex[:8]}"
        def export():
            with production_view.sequence(**origin) as seq:
                return post.export(seq,step,target,**options)
        def done(info):
            action = "已复用同一 APDL 结果包" if info["duplicate_reused"] else "已导出 APDL 结果包"
            self.status.set(f"{action} · {info['export_directory']}")
        self.task("正在导出 APDL 结果包",export,done)

    def apdl_find_frame(self):
        origin = self.apdl_origin()
        selection = simpledialog.askstring("定位结果事件","输入精确物理时间（s）或事件 ID",parent=self.root)
        if not selection:
            return
        dataset = self.dataset
        def resolve():
            with production_view.sequence(**origin) as seq:
                value = selection.strip()
                if any(row["event"]==value for row in seq.rows):
                    return apdl_post.chosen_step(seq,event=value)
                return apdl_post.chosen_step(seq,when=value)
        def display(step):
            if self.dataset is dataset:
                self.frame_index.set(str(step))
                self.show_frame()
        self.task("正在查找物理时刻",resolve,display)

    def edit_route(self):
        require(not self.parameterized(),"自动路径在「基板与参数化打印道」编辑。复杂路径使用外部路径项目")
        return super().edit_route()

    def import_route(self):
        require(not self.parameterized(),"请先新建或打开外部路径项目")
        return super().import_route()

    def import_gcode(self):
        require(not self.parameterized(),"请先新建或打开外部路径项目")
        return super().import_gcode()

    def apply_robot_profile(self):
        require(not self.parameterized(),"请选择外部路径模板再应用机器人映射")
        return super().apply_robot_profile()

    def scan_dialog(self):
        require(not self.parameterized(),"基板打印可另存副本调整道数、尺寸与材料。激光扫描使用「激光对照与参数扫描」")
        return super().scan_dialog()


def launch(path=None, *, native_result=None):
    base.chart_runtime()
    root = tk.Tk()
    app = Workbench(root)
    if path:
        app.open(path)
    if native_result:
        root.after_idle(lambda: app.task("正在核对原生结果索引和物理时钟",
                                        lambda: production_view.open_run(*native_result),
                                        lambda data: app.bind_substrate_result(data,*native_result)))
    root.mainloop()
