"""SI conversion, reusable device settings and reproducible laser studies."""

from copy import deepcopy
from decimal import Decimal, InvalidOperation
from itertools import product
from math import isfinite, prod
from pathlib import Path

from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file
from ansys_simulation_agent.apdl_workbench import project
from ansys_simulation_agent.apdl_workbench_v11.sources import powers

from . import beams, model


TEMPLATE = "APDL_WORKBENCH_LASER_DEVICE_V1"
STUDY = "APDL_WORKBENCH_LASER_STUDY_V1"
PAIR_PRESETS = (("laser_a_only", "仅 A", (True, False)), ("laser_b_only", "仅 B", (False, True)),
                ("laser_ab", "双开", (True, True)), ("laser_off", "全关", (False, False)))
CLOCK_KEYS = ("schedule", "path_schedule", "power_curve")
SCAN_FIELDS = ("gap_mm", "total_effective_W", "share_a_pct", "diameter_a_mm", "diameter_b_mm")


def number(value, label, *, minimum=None, maximum=None, strict_min=False):
    try:
        parsed = Decimal(str(value).strip())
        result = float(parsed)
    except (ValueError, InvalidOperation, OverflowError) as exc:
        raise ValueError(f"{label} 需要有效数值") from exc
    require(isfinite(result) and (minimum is None or (result > minimum if strict_min else result >= minimum))
            and (maximum is None or result <= maximum), f"{label} 超出有效范围")
    return result


def size_text(metres, *, diameter=False):
    scale = 2000 if diameter else 1000
    return format((Decimal(str(metres))*scale).normalize(), "f")


def metres(text, label, *, diameter=False, positive=False):
    number(text,label,minimum=0. if positive else None,strict_min=positive)
    value = float(Decimal(str(text).strip()) / (2000 if diameter else 1000))
    require(not positive or value > 0, f"{label} 过小")
    return value


def radii(source):
    return source["spot"]["radii_m"] if "spot" in source else [source["radius_m"]]*2


def editable_document(doc):
    """Promote the legacy event-powered laser to an explicit source on a draft only."""
    draft = deepcopy(doc)
    require("archive" not in draft, "请打开可编辑的科研项目")
    if "laser_system" in draft:
        return draft
    geometry_only = bool(draft.get("geometry_review",{}).get("unresolved"))
    motion = model.motions_of(draft)
    rating = max((m.laser_W for m in motion),default=0.)
    sources = []
    if rating:
        require(not geometry_only, "几何预览项目的旧路径功率须为零")
        source = deepcopy(beams.EXAMPLE_SOURCE)
        source.update(radius_m=draft["laser"]["radius_m"],cutoff_radius_ratio=draft["laser"]["cutoff_sigma"],
                      active_kinds=sorted({m.kind for m in motion if m.laser_W}))
        source["power"].update(W=rating,source=draft["laser"]["source"])
        source["schedule"] = [{"start_s":str(m.left_s),"stop_s":str(m.right_s),"power_factor":m.laser_W/rating}
                              for m in motion if m.laser_W]
        sources.append(source)
    if draft["path"]["format"] == "events_si":
        for event in draft["path"]["events"]:
            event["laser_W"] = 0.
    else:
        draft["path"]["power_W_per_unit"] = 0.
    draft["laser_system"] = {"heads":[],"sources":sources}
    return draft


def with_device(doc, system, *, adopt_materials=False):
    draft = deepcopy(doc)
    draft["laser_system"] = deepcopy(system)
    if adopt_materials:
        require(draft["path"]["format"] == "events_si" and system.get("heads")
                and "device_provenance" not in doc, "只有可编辑的标准事件路径可按打印头分配沉积材料")
        for event in draft["path"]["events"]:
            if event["kind"] == "deposit":
                event.pop("material",None)
        beams.bind(draft)
    return draft


def save_template(path, name, system, *, include_clock):
    require(isinstance(name,str) and name.strip(), "请填写设备模板名称")
    body = deepcopy(system)
    require(body.get("sources") or body.get("heads"), "空设备无需保存模板")
    if not include_clock:
        for source in body["sources"]:
            require(source.get("tracking") != "INDEPENDENT", "独立轨迹需要选择「包含当前工艺时间表」")
            for key in CLOCK_KEYS:
                source.pop(key,None)
    # A numeric material ID and its birth temperature belong to the target project.
    for head in body.get("heads",[]):
        head.pop("material",None)
        head.pop("deposition_temperature_K",None)
    target = project.output_directory(path)
    project.write_exclusive(target,{"schema":TEMPLATE,"units":"SI","name":name.strip(),
                                    "includes_process_clock":bool(include_clock),"laser_system":body})
    return target


def load_template(path, *, geometry_only):
    data = project.load_json(path)
    require(data.get("schema")==TEMPLATE and data.get("units")=="SI", "请选择保存的激光设备模板")
    body = data["laser_system"]
    require(isinstance(body.get("sources"),list) and isinstance(body.get("heads",[]),list), "设备模板结构无效")
    for source in body["sources"]:
        if geometry_only:
            source.pop("power",None)
        elif "power" not in source:
            source["power"] = {"basis":"EFFECTIVE_W","W":0.,"source":""}
    return body


def pair_of(system, a, b):
    sources = {s["id"]:s for s in system["sources"]}
    require(a != b and a in sources and b in sources, "请选择两束不同的已有激光")
    return sources[a], sources[b]


def presets(a, b):
    return [{"name":name,"label":label,"beams":[a,b],"enabled":list(flags)} for name,label,flags in PAIR_PRESETS]


def scan_specs(a,b,values):
    require(set(values) <= set(SCAN_FIELDS) and any(values.values()), "至少输入一个扫描参数")
    axes = [tuple(values.get(key) or [None]) for key in SCAN_FIELDS]
    require(prod(map(len,axes)) <= 50, "一次最多生成 50 个工况")
    return [{"name":f"laser_scan_{index:03d}","beams":[a,b],"enabled":[True,True]}
            | {field:value for field,value in zip(SCAN_FIELDS,row,strict=True) if value is not None}
            for index,row in enumerate(product(*axes),1)]


def effective_power(source, watts):
    card = source["power"]
    old_watts = card["W"]
    if card["basis"] == "NOMINAL_W_TIMES_ABSORPTIVITY":
        eta = card["absorptivity"]
        require(watts == 0 or eta > 0, "正有效功率需要非零吸收率")
        watts = watts/eta if eta else 0.
    card["W"] = watts
    if watts != old_watts:
        card["source"] = "激光扫描设定。基准来源 " + card["source"]
    powers(source)


def variant(doc, spec):
    require(set(spec) <= {"name","label","beams","enabled",*SCAN_FIELDS}, "存在未知激光扫描变量")
    clone = project.copy_project(doc,spec["name"])
    clone["title"] = f"{doc['title']} · {spec.get('label',spec['name'])}"
    system = clone["laser_system"]
    a,b = pair_of(system,*spec["beams"])
    flags = spec["enabled"]
    require(isinstance(flags,list) and len(flags)==2 and all(type(v) is bool for v in flags), "两个开关状态无效")
    for source in system["sources"]:
        source["enabled"] = flags[0] if source is a else flags[1] if source is b else False
    if "gap_mm" in spec:
        gap = metres(spec["gap_mm"],"纵向间距")
        require(gap >= 0, "纵向间距须大于或等于零")
        positions = []
        for source in (a,b):
            require(source.get("tracking","FOLLOW_NOZZLE") == "FOLLOW_NOZZLE", "间距扫描需要两束随喷嘴运动的光斑")
            frame,offset = beams.offset_of(source)
            require(frame == "NOZZLE_LOCAL", "间距扫描使用喷嘴局部 X 轴")
            positions.append(offset)
        x,y = (p[0] for p in positions)
        middle,sign = (x+y)/2, 1 if x>=y else -1
        for source,offset in zip((a,b),positions,strict=True):
            source.update(offset_frame="NOZZLE_LOCAL",offset_m=[middle+sign*gap/2,*offset[1:]])
            sign = -sign
    if "total_effective_W" in spec or "share_a_pct" in spec:
        require("power" in a and "power" in b, "两束光都需要定义实际功率后才能扫描 W")
        pa,pb = powers(a),powers(b)
        total = number(spec.get("total_effective_W",pa+pb),"两束总有效功率",minimum=0.)
        if "share_a_pct" in spec:
            share = number(spec["share_a_pct"],"A 功率比例",minimum=0.,maximum=100.)/100
        else:
            require(pa+pb > 0 or total == 0, "原总功率为零，提高总功率时请指定 A 的功率比例")
            share = pa/(pa+pb) if pa+pb else 0.
        assigned = total*share
        effective_power(a,assigned)
        effective_power(b,total-assigned)
    for field,source in zip(("diameter_a_mm","diameter_b_mm"),(a,b),strict=True):
        if field in spec:
            radius = metres(spec[field],"1/e² 直径",diameter=True,positive=True)
            if "spot" in source:
                r1,r2 = radii(source)
                source["spot"]["radii_m"] = [radius,r2*(radius/r1)]
            else:
                source["radius_m"] = radius
    return clone


def source_pinned_inputs(doc, directory):
    base = deepcopy(doc)
    if not base.get("geometry_review",{}).get("unresolved"):
        base["materials"] = list(project.material_cards(base,directory).values())
        for card in base["materials"]:
            for item in card.get("cure",{}).get("law",{}).get("fit",{}).values():
                if isinstance(item,dict) and "path" in item:
                    item["path"] = str((directory/item["path"]).resolve(strict=True))
    for item in base.get("baseline_evidence",[]):
        item["path"] = str((directory/item["path"]).resolve(strict=True))
    return base


def save_study(doc, directory, specs, target, *, origin=None):
    require(1 <= len(specs) <= 50 and len({s["name"] for s in specs}) == len(specs), "工况名称须唯一")
    base = source_pinned_inputs(doc,Path(directory))
    base["results"] = []
    out = project.output_directory(target)
    out.mkdir(parents=True,exist_ok=False)
    source = out/"BASE_PROJECT.apdl.json"
    project.write_exclusive(source,base)
    source_sha = sha_file(source)
    cases = []
    for spec in specs:
        row = {"name":spec["name"],"parameters":spec}
        try:
            trial = variant(base,spec)
            trial["scan_provenance"] = {"base":str(source),"sha256":source_sha,"parameters":spec}
            case = out/spec["name"]/(spec["name"]+".apdl.json")
            compiled = model.compile_document(trial,out)
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            row.update(status="BLOCKED_CONFIGURATION",detail=str(exc))
        else:
            summary = model.plan(trial,compiled)
            project.write_exclusive(case,trial)
            plan = case.parent/"PLAN.json"
            project.write_exclusive(plan,summary)
            row.update(status=summary["status"],project=str(case),project_sha256=sha_file(case),plan=str(plan),
                       results_directory=str(case.parent/"results"),source_integrals=summary["source_integrals"],
                       source_integral_unit=summary["source_integral_unit"])
        cases.append(row)
    result = {"schema":STUDY,"base":str(source),"base_sha256":source_sha,
              "original_project":str(origin) if origin else None,"cases":cases,"native_starts":0}
    project.write_exclusive(out/"SCAN_PLAN.json",result)
    return result
