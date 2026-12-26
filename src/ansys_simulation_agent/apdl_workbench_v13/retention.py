"""Per-project native checkpoint policy and live storage estimate."""

from fractions import Fraction
import shutil

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_platform_phase3.history import require


PROFILES = {"TEST": 0, "RESEARCH": 64}


def policy(doc, process):
    solver = doc["solver"]
    entry = solver.get("retention", {})
    default = "TEST" if doc["case_class"] == "validation" else "RESEARCH"
    profile = entry.get("profile", default)
    require(profile in PROFILES and set(entry) <= {"profile", "every", "steps", "times_s"},
            "保存策略须选 TEST 或 RESEARCH")
    require(profile == "RESEARCH" or doc["case_class"] == "validation",
            "标定和预测项目须采用正式科研保存策略")
    every = entry.get("every", PROFILES[profile])
    require(type(every) is int and every >= 0, "检查点间隔必须是非负整数")
    count = len(process.intervals)
    clock = {frame.right_s: frame.index for frame in process.intervals}
    times = {Fraction(str(value)) for value in entry.get("times_s", [])}
    require(times <= clock.keys(), "原生出图时刻必须与实际编译的物理步终点一致")
    manual = entry.get("steps", []) if entry else solver.get("checkpoint_steps") or []
    require(isinstance(manual, list) and all(type(i) is int and 1 <= i <= count for i in manual),
            "额外检查点步号须在物理时钟范围内")
    marks = {1, min(2, count), min(3, count), count, *manual, *(clock[t] for t in times)}
    if every:
        marks.update(range(every, count+1, every))
    steps = sorted(marks)
    return {"profile": profile, "every": every, "extra_steps": sorted(set(manual)),
            "extra_times_s": [str(t) for t in sorted(times)], "steps": steps,
            "times_exact_s": [str(process.intervals[i-1].right_s) for i in steps]}


def disk_warning(estimate, resources):
    paths = storage.storage_paths()
    free = shutil.disk_usage(paths.mapdl_run_root).free
    guard_floor = int(paths.free_space_gib[estimate["storage_class"]] * 1024**3)
    needed = max(resources["startup_disk_bytes"], estimate["working_hard_cap_bytes"], guard_floor)
    return {"free_GiB": free/1024**3, "startup_floor_GiB": needed/1024**3,
            "warning": "工作区卷可用空间低于启动余量" if free < needed else None}
