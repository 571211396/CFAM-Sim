"""Editable track heights and geometry for new substrate project revisions."""

from copy import deepcopy
from dataclasses import dataclass, replace

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require

from . import recipe


SCHEMA = "APDL_SUBSTRATE_TRACKS_V2"


@dataclass(frozen=True)
class Track(recipe.Track):
    height: float


def upgrade(doc):
    draft = deepcopy(doc)
    data = draft[recipe.KEY]
    require(data["schema"] in {recipe.SCHEMA, SCHEMA}, "无法识别的基板建模格式")
    data["schema"] = SCHEMA
    return draft


def new_project(identifier, title=None):
    return upgrade(recipe.new_project(identifier, title))


def resolve(doc):
    """Retain the original XY route and assign each strip its own top plane."""
    source = doc[recipe.KEY]
    require(source["schema"] == SCHEMA, "请选择新版基板项目")
    legacy = deepcopy(doc)
    layers = legacy[recipe.KEY]["layers"]
    legacy[recipe.KEY]["schema"] = recipe.SCHEMA
    heights = {}
    for layer, row in enumerate(layers, 1):
        for key, override in row.get("track_overrides", {}).items():
            if "height_m" in override:
                heights[layer, int(key)] = recipe.number(override.pop("height_m"), "单道高度", positive=True)
    layout = recipe.resolve(legacy)
    by_layer = {}
    for track in layout.tracks:
        by_layer.setdefault(track.layer, []).append(track)
    z = float(layout.origin[2] + layout.size[2])
    tracks, spans = [], []
    for layer, group in by_layer.items():
        layer_heights = []
        for old in group:
            height = heights.get((layer, old.number), layout.heights[layer-1])
            top = z + height
            track = Track(**vars(old), height=height)
            tracks.append(replace(track, start=(*old.start[:2], top), end=(*old.end[:2], top)))
            layer_heights.append(height)
        span = max(layer_heights)
        spans.append(span)
        z += span
    return replace(layout, tracks=tuple(tracks), heights=tuple(spans),
                   events=recipe.route(tracks, source["deposition"]))


def endpoint(start, length, bearing):
    stop = np.asarray(start) + recipe.number(length, "道长", positive=True)*recipe.direction(bearing)
    return stop.tolist()


def edit_track_list(doc, layer, *, remove=None, insert_after=None):
    """Change one layer while retaining the physical positions and order of its other tracks."""
    data = doc[recipe.KEY]
    row = data["layers"][layer-1]
    tracks = {track.number: track for track in resolve(doc).tracks if track.layer == layer}
    previous = deepcopy(row.get("track_overrides", {}))
    order = list(row["order"] or sorted(tracks))
    require(remove is None or (remove in tracks and len(tracks)>1), "每层至少保留一条打印道")
    require(remove is None or insert_after is None, "请选择新增或删除")
    if remove is None:
        require(len(tracks)<recipe.MAX_TRACKS, "超出每层打印道预算")
        anchor = insert_after or order[-1]
        require(anchor in tracks, "请选择本层的一条打印道")
        track = tracks[anchor]
        direction = np.subtract(track.end[:2],track.start[:2])
        direction /= np.linalg.norm(direction)
        offset = data["deposition"]["pitch_m"]*np.array([-direction[1],direction[0]])
        base = data["substrate"]
        lower = np.asarray(base["origin_m"][:2])
        upper = lower + base["dimensions_m"][:2]
        position = None
        for shift in (offset, -offset):
            start, end = np.asarray(track.start[:2])+shift, np.asarray(track.end[:2])+shift
            endpoint_in_use = any(
                all(np.linalg.norm(a-b)<=recipe.TOL for a,b in zip((start,end),pair))
                for other in tracks.values() for pair in ((other.start[:2],other.end[:2]),(other.end[:2],other.start[:2])))
            if (np.all(track.corners()+shift >= lower-recipe.TOL)
                    and np.all(track.corners()+shift <= upper+recipe.TOL) and not endpoint_in_use):
                position = shift
                break
        require(position is not None, "基板边界内没有空闲的相邻道位置，请调整道中心间距或使用本层道数")
        number = len(tracks)+1
        a, b = np.array(track.start[:2])+position, np.array(track.end[:2])+position
        if row["pattern"] == "SERPENTINE":
            a, b = b, a
        previous[str(number)] = previous.get(str(anchor), {}) | {
            "start_xy_m": a.tolist(), "end_xy_m": b.tolist(), "prebuilt": False}
        order.insert(order.index(anchor)+1, number)
    else:
        order.remove(remove)
    for number, track in tracks.items():
        previous[str(number)] = previous.get(str(number), {}) | {
            "start_xy_m": list(track.start[:2]), "end_xy_m": list(track.end[:2])}
    renumber = {n: i for i,n in enumerate(sorted(order),1)}
    row.update(tracks=len(order), order=[renumber[n] for n in order],
               track_overrides={str(renumber[n]):previous[str(n)] for n in order})
    return renumber.get(number) if remove is None else None
