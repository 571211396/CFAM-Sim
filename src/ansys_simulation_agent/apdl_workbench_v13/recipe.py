"""Resolve independent substrate and deposition settings into SI tracks and motions."""

from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
import math

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_workbench import project


KEY = "substrate_print"
SCHEMA = "APDL_SUBSTRATE_TRACKS_V1"
PATTERNS = ("SAME_DIRECTION", "SERPENTINE")
BOTTOM_TYPES = ("AMBIENT", "ADIABATIC", "CONVECTION")
MAX_TRACKS = 512
MAX_LAYERS = 128
TOL = 1e-12


def number(value, name, *, positive=False, nonnegative=False):
    require(type(value) in (int, float) and math.isfinite(value), f"{name} 需要有限数值")
    require(not positive or value > 0, f"{name} 必须大于零")
    require(not nonnegative or value >= 0, f"{name} 不得为负")
    return float(value)


def vector(values, size, name, *, positive=False):
    require(isinstance(values, (list, tuple)) and len(values) == size, f"{name} 需要 {size} 个数值")
    return np.array([number(value, name, positive=positive) for value in values])


def count(value, limit, name):
    require(type(value) is int and 1 <= value <= limit, f"{name} 必须在 1 至 {limit} 之间")
    return value


def material(value):
    return count(value, 999, "材料编号")


def duration(value, name):
    require(type(value) in (str, int, float), f"{name} 需要秒数")
    try:
        amount = Fraction(str(value))
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError(f"{name} 需要有效秒数") from error
    require(amount >= 0, f"{name} 不得为负")
    return amount


def layer_defaults():
    return {"tracks": 1, "angle_deg": 0., "material": 2, "pattern": "SAME_DIRECTION",
            "order": [], "prebuilt": False, "track_overrides": {}}


def new_project(identifier, title=None):
    doc = project.make_project(identifier, title or "基板与单道打印")
    doc.update(mode="DEPOSITION_THERMAL", backend="AUTO", existing=[], outputs={"fields": ["temperature", "energy"]})
    doc.pop("geometry", None)
    doc["path"] = {"format":"events_si","events":[]}
    doc["materials"][0].update(name="合成基板 · 数值校核", polymer_family="NON_POLYMER", cure={"reactive": False})
    doc["materials"][1]["name"] = "合成打印料 · 数值校核"
    doc["boundaries"]["initial_K"] = 298.5
    doc["solver"].update(max_step_s="1/40", checkpoint_steps=None)
    doc["laser_system"] = {"heads": [], "sources": []}
    doc["laser"]["source"] = "逐束有效功率和出处由项目填写"
    doc[KEY] = {
        "schema": SCHEMA,
        "substrate": {"origin_m": [0., 0., 0.], "dimensions_m": [.008, .004, .0008],
                      "mesh_m": [.001, .001, .0004], "material": 1, "initial_K": 298.5,
                      "material_angle_deg": 0., "bottom": {"type": "AMBIENT"}},
        "deposition": {"length_m": .006, "width_m": .001, "height_m": .0004,
                       "pitch_m": .001, "mesh_m": [.00075, .0005, .0004], "speed_m_s": .005,
                       "travel_m_s": .012, "clearance_m": .0005, "track_wait_s": "0", "layer_wait_s": "0",
                       "retract_s": "0", "cool_s": "4/5", "release_at_end": False},
        "layers": [layer_defaults()],
    }
    return doc


@dataclass(frozen=True)
class Track:
    layer: int
    number: int
    start: tuple
    end: tuple
    width: float
    speed: float
    material: int
    fiber_angle: float
    prebuilt: bool
    head: str | None
    wait: Fraction | None

    @property
    def name(self):
        return f"track_{self.number:03d}"

    def corners(self):
        start, end = np.array(self.start[:2]), np.array(self.end[:2])
        tangent = (end - start) / np.linalg.norm(end - start)
        side = self.width / 2 * np.array([-tangent[1], tangent[0]])
        return np.array([start - side, start + side, end - side, end + side])


@dataclass(frozen=True)
class Layout:
    origin: np.ndarray
    size: np.ndarray
    base_mesh: np.ndarray
    print_mesh: np.ndarray
    base_material: int
    base_angle: float
    initial: float
    bottom: dict
    heights: tuple
    tracks: tuple
    events: tuple


def bottom_condition(raw):
    kind = raw["type"]
    require(kind in BOTTOM_TYPES, "底部目前支持同环境对流、单独对流和绝热。定温与直接热流尚未开放")
    if kind == "CONVECTION":
        require(set(raw) == {"type", "ambient_K", "film_W_m2K"}, "单独底部对流需要流体温度和对流系数")
        number(raw["ambient_K"], "底部流体温度", positive=True)
        number(raw["film_W_m2K"], "底部对流系数", positive=True)
    else:
        require(set(raw) == {"type"}, "该底部边界无需附加温度或热流")
    return deepcopy(raw)


def direction(angle):
    angle = math.radians(number(angle, "铺放方向") % 360.)
    return np.round([math.cos(angle), math.sin(angle)], 15)


def resolve_tracks(layers, printing, origin, size):
    require(isinstance(layers, list), "需要逐层设置")
    count(len(layers), MAX_LAYERS, "打印层数")
    length = number(printing["length_m"], "道长", positive=True)
    pitch = number(printing["pitch_m"], "道中心间距", positive=True)
    default_h = number(printing["height_m"], "层高", positive=True)
    width = number(printing["width_m"], "道宽", positive=True)
    speed = number(printing["speed_m_s"], "打印速度", positive=True)
    heights, tracks, z = [], [], float(origin[2] + size[2])
    for index, lay in enumerate(layers, 1):
        n = count(lay["tracks"], MAX_TRACKS, f"第 {index} 层道数")
        require(len(tracks) + n <= MAX_TRACKS, "超出参数化模型的总道数预算")
        height = number(lay.get("height_m", default_h), "该层高度", positive=True)
        heights.append(height)
        z += height
        material(lay["material"])
        angle = number(lay["angle_deg"], "铺放方向")
        long = direction(angle)
        transverse = np.array([-long[1], long[0]])
        center = origin[:2] + size[:2] / 2 + vector(lay.get("offset_xy_m", [0., 0.]), 2, "层中心偏移")
        order = lay.get("order") or list(range(1, n + 1))
        require(all(type(i) is int for i in order) and sorted(order) == list(range(1, n + 1)), "打印顺序必须列出本层每道且各出现一次")
        require(lay["pattern"] in PATTERNS and type(lay.get("prebuilt", False)) is bool, "检查铺放方式及预置层开关")
        overrides = lay.get("track_overrides", {})
        require(set(overrides) <= {str(i) for i in order}, "单道覆盖引用了本层不存在的道")
        for ordinal, i in enumerate(order):
            item = overrides.get(str(i), {})
            require(set(item) <= {"start_xy_m", "end_xy_m", "material", "width_m", "speed_m_s",
                                  "fiber_angle_deg", "prebuilt", "wait_after_s", "head_id"}, "未知的单道参数")
            require(("start_xy_m" in item) == ("end_xy_m" in item), "自定义道必须同时填写起点和终点")
            if "start_xy_m" in item:
                a, b = (vector(item[key], 2, "道端点") for key in ("start_xy_m", "end_xy_m"))
            else:
                middle = center + (i - (n+1)/2) * pitch * transverse
                a, b = middle - length/2 * long, middle + length/2 * long
                if lay["pattern"] == "SERPENTINE" and ordinal % 2:
                    a, b = b, a
            delta = b - a
            require(np.linalg.norm(delta) > TOL, "道的起点和终点过近")
            fiber = number(item.get("fiber_angle_deg", math.degrees(math.atan2(delta[1], delta[0]))), "纤维方向")
            prebuilt = item.get("prebuilt", lay.get("prebuilt", False))
            head = item.get("head_id")
            require(type(prebuilt) is bool and (head is None or isinstance(head, str) and head.strip()), "无效的预置或打印头设置")
            tracks.append(Track(index, i, (*map(float, a), z), (*map(float, b), z),
                                number(item.get("width_m", width), "道宽", positive=True),
                                number(item.get("speed_m_s", speed), "打印速度", positive=True),
                                material(item.get("material", lay["material"])), fiber, prebuilt, head,
                                duration(item["wait_after_s"], "单道等待") if "wait_after_s" in item else None))
    return tuple(heights), tuple(tracks)


def route(tracks, printing):
    track_wait = duration(printing["track_wait_s"], "道间等待")
    layer_wait = duration(printing["layer_wait_s"], "层间等待")
    retract = duration(printing["retract_s"], "回拉时间")
    cool = duration(printing["cool_s"], "冷却时间")
    speed = number(printing["travel_m_s"], "空走速度", positive=True)
    clearance = number(printing["clearance_m"], "空走抬高量", nonnegative=True)
    events = []

    def hold(kind, point, dt, head):
        if dt or kind == "release":
            events.append({"kind": kind, "points_m": [list(point)], "duration_s": str(dt), "laser_W": 0., "head_id": head})

    previous = None
    for track in tracks:
        if track.prebuilt:
            continue
        if previous:
            hold("extruder", previous.end, retract, previous.head)
            if previous.layer != track.layer:
                hold("dwell", previous.end, layer_wait, previous.head)
            hold("dwell", previous.end, previous.wait if previous.wait is not None else
                 track_wait if previous.layer == track.layer else Fraction(0), previous.head)
            a, b = previous.end, track.start
            if a != b:
                safe_z = max(a[2], b[2]) + clearance
                points = (a, (*a[:2], safe_z), (*b[:2], safe_z), b) if clearance else (a, b)
                distinct = [point for i, point in enumerate(points) if not i or point != points[i-1]]
                require(all(math.dist(p, q) > TOL for p, q in zip(distinct, distinct[1:])), "空走端点过近")
                events.append({"kind": "travel", "points_m": [list(p) for p in distinct], "speed_m_s": speed,
                               "laser_W": 0., "head_id": track.head})
        events.append({"kind": "deposit", "points_m": [list(track.start), list(track.end)], "layer": track.layer,
                       "track": track.name, "material": track.material, "width_m": track.width,
                       "fiber_angle_deg": track.fiber_angle, "speed_m_s": track.speed, "laser_W": 0., "head_id": track.head})
        previous = track
    require(previous is not None, "至少保留一条待沉积打印道")
    hold("cool", previous.end, cool, previous.head)
    release = printing.get("release_at_end", False)
    require(type(release) is bool and (not release or cool > 0), "启用结构释放时需设置冷却阶段")
    if release:
        hold("release", previous.end, Fraction(0), previous.head)
    return tuple(events)


def resolve(doc):
    data = doc[KEY]
    require(data["schema"] == SCHEMA and "archive" not in doc and "device_provenance" not in doc,
            "请选择可编辑的基板与参数化打印道项目")
    base, printing = data["substrate"], data["deposition"]
    origin = vector(base["origin_m"], 3, "基板原点")
    size = vector(base["dimensions_m"], 3, "基板尺寸", positive=True)
    heights, tracks = resolve_tracks(data["layers"], printing, origin, size)
    for track in tracks:
        corners = track.corners()
        require(np.all(corners >= origin[:2]-TOL) and np.all(corners <= origin[:2]+size[:2]+TOL),
                f"第 {track.layer} 层第 {track.number} 道超出基板平面范围")
    return Layout(origin, size, vector(base["mesh_m"], 3, "基板网格", positive=True),
                  vector(printing["mesh_m"], 3, "打印道网格", positive=True), material(base["material"]),
                  number(base["material_angle_deg"], "基板材料轴"), number(base["initial_K"], "基板初温", positive=True),
                  bottom_condition(base["bottom"]), heights, tracks, route(tracks, printing))
