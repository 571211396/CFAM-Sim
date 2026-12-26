"""Temperature tables, MAPDL cards and the sensible-energy integral."""

import csv
from pathlib import Path

import numpy as np

from ansys_simulation_agent.apdl_platform_phase3.history import require, sha_file
from ansys_simulation_agent.apdl_platform_smp.surface import num
from ansys_simulation_agent.apdl_workbench import project


DENS = "density_kg_m3"
CP = "heat_capacity_J_kgK"
K = "conductivity_W_mK"
FIXED_VOLUME = "EFFECTIVE_VOLUMETRIC_CAPACITY_ON_FIXED_MESH"
MAX_POINTS = 100


def positive(value, label):
    require(not isinstance(value, bool), f"{label} 必须为正数")
    result = float(value)
    require(np.isfinite(result) and result > 0, f"{label} 必须为有限正数")
    return result


def conductivity(value):
    values = value if isinstance(value, (list, tuple)) else [value] * 3
    require(len(values) == 3, "导热率须为各向同性值或局部 X、Y、Z 三轴值")
    return [positive(v, "导热率") for v in values]


def table_commands(mid, temperatures, columns):
    """Emit a fresh temperature grid with APDL's six entries per command."""
    grid = tuple(temperatures)
    require(2 <= len(grid) <= MAX_POINTS and all(b > a for a, b in zip(grid, grid[1:])),
            "MPTEMP 需要 2–100 个递增温度点")
    yield "MPTEMP"
    for offset in range(0, len(grid), 6):
        yield f"MPTEMP,{offset+1}," + ",".join(map(num, grid[offset:offset+6]))
    for label, values in columns.items():
        require(len(values) == len(grid), f"{label} 未覆盖全部温度点")
        for offset in range(0, len(grid), 6):
            yield f"MPDATA,{label},{mid},{offset+1}," + ",".join(map(num, values[offset:offset+6]))


class ThermalLaw:
    """Linear material interpolation with an exact piecewise integral of rho*C."""

    def __init__(self, raw, *, mode, ambient):
        self.base = project.thermal_properties({k:v for k,v in raw.items() if k != "temperature_table"})
        self.datum = float(ambient)
        bounds = raw["valid_T_K"]
        require(len(bounds) == 2, "材料需要有效温区上下限")
        lo, hi = (positive(v, "温区") for v in bounds)
        require(lo < hi, "材料有效温区必须递增")
        self.domain = (lo, hi)
        source = raw.get("temperature_table")
        self.tabulated = bool(source)
        if source is None:
            source = {"temperature_K":[lo,hi]}
        require(isinstance(source, dict) and "temperature_K" in source
                and set(source) <= {"temperature_K", DENS, CP, K}, "温变材料表字段不正确")
        self.grid = np.array([positive(v, "材料表温度") for v in source["temperature_K"]])
        n = len(self.grid)
        require(2 <= n <= MAX_POINTS and np.all(np.diff(self.grid) > 0)
                and self.grid[0] == lo and self.grid[-1] == hi,
                "材料表须含 2–100 个不重复的递增温度点，并覆盖声明温区两端")
        self.rho = np.array([positive(v, "密度") for v in source.get(DENS, [self.base.density]*n)])
        self.cp = np.array([positive(v, "显热比热") for v in source.get(CP, [self.base.heat_capacity]*n)])
        self.k = np.array([conductivity(v) for v in source.get(K, [self.base.conductivity_W_mK]*n)])
        require(self.rho.shape == self.cp.shape == (n,) and self.k.shape == (n, 3),
                "每个温度点须有对应的材料属性值")
        self.variable_density = bool(np.any(self.rho != self.rho[0]))
        if self.variable_density:
            require(mode == "DEPOSITION_THERMAL" and raw.get("density_basis") == FIXED_VOLUME,
                    "温变密度仅可作为纯热固定体积有效热容。固化及结构需固定参考密度")
        else:
            require(np.all(self.rho == self.base.density),
                    "恒定密度表必须与材料的参考质量密度一致")
        if self.tabulated:
            require(lo <= self.datum <= hi, "环境温度必须在温变材料表内以定义出生与储热账本")
        self._rho_slope = np.diff(self.rho) / np.diff(self.grid)
        self._cp_slope = np.diff(self.cp) / np.diff(self.grid)
        self._prefix = np.r_[0., np.cumsum(self._integrate_segment(
            np.arange(n-1), np.diff(self.grid)))]
        self._zero = self._primitive(self.datum)

    def commands(self, mid):
        if not self.tabulated:
            for property_name, value in zip(("DENS", "C", "KXX", "KYY", "KZZ"),
                    (self.base.density, self.base.heat_capacity, *self.base.conductivity_W_mK), strict=True):
                yield f"MP,{property_name},{mid},{num(value)}"
            return
        yield from table_commands(mid, self.grid,
            {"DENS":self.rho,"C":self.cp,"KXX":self.k[:,0],"KYY":self.k[:,1],"KZZ":self.k[:,2]})

    def capacity(self, temperature):
        return np.interp(temperature, self.grid, self.rho) * np.interp(temperature, self.grid, self.cp)

    def conductivities(self, temperature):
        return np.stack([np.interp(temperature, self.grid, values) for values in self.k.T], axis=-1)

    def _integrate_segment(self, i, delta):
        rho, cp = self.rho[i], self.cp[i]
        a, b = self._rho_slope[i], self._cp_slope[i]
        return delta * (rho*cp + delta*((rho*b + cp*a)/2 + delta*a*b/3))

    def _primitive(self, temperature):
        clipped = np.clip(temperature, *self.domain)
        i = np.clip(np.searchsorted(self.grid, clipped, side="right")-1, 0, len(self.grid)-2)
        return self._prefix[i] + self._integrate_segment(i, clipped-self.grid[i])

    def enthalpy(self, temperature):
        if not self.tabulated:
            return self.base.density*self.base.heat_capacity*(temperature-self.datum)
        return self._primitive(temperature)-self._zero


def import_table(path, *, sheet=None):
    """Read one material table, with explicit units and no implicit extrapolation."""
    path = Path(path).resolve(strict=True)
    require(path.drive.upper() == __import__("ansys_simulation_agent.portable",fromlist=["DRIVE"]).DRIVE, "材料表请放在 工作区所在卷")
    before = sha_file(path)
    if path.suffix.lower() == ".xlsx":
        from . import spreadsheets

        rows = iter(spreadsheets.read(path, sheet))
    else:
        require(path.suffix.lower() == ".csv" and sheet is None, "请选择 CSV 或 Excel .xlsx")
        require(path.stat().st_size<=256<<10,"CSV 材料表超过 256 KiB")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = iter(list(csv.reader(stream)))
    header = next(rows, [])
    headers = [str(x).strip() for x in header]
    temp = set(headers) & {"temperature_K", "temperature_C"}
    k_xyz = ("kx_W_mK", "ky_W_mK", "kz_W_mK")
    k_header = {"k_W_mK"} if "k_W_mK" in headers else set(k_xyz) & set(headers)
    require(len(temp) == 1 and len(headers) == len(set(headers)) and len(k_header) in (0,1,3)
            and (len(k_header) != 1 or k_header == {"k_W_mK"})
            and set(headers) <= temp | {CP,DENS} | k_header
            and len(headers) >= 2, "表头须为 K 或 ℃、显热比热/密度及单列或三轴导热率")
    t = next(iter(temp))
    columns = {"temperature_K":[]}
    for key in (DENS, CP):
        if key in headers:
            columns[key] = []
    if k_header:
        columns[K] = []
    for line, row in enumerate(rows, 2):
        if all(value in (None, "") for value in row):
            continue
        require(len(row) == len(headers) and all(value not in (None, "") for value in row),
                f"材料表第 {line} 行有缺项或列数不同")
        entry = dict(zip(headers, row, strict=True))
        require(not isinstance(entry[t],bool),f"材料表第 {line} 行的温度必须是数值")
        columns["temperature_K"].append(positive(float(entry[t])+(273.15 if t.endswith("_C") else 0), "绝对温度"))
        for key in (DENS,CP):
            if key in columns:
                columns[key].append(positive(entry[key], key))
        if k_header:
            value = entry["k_W_mK"] if len(k_header)==1 else [entry[key] for key in k_xyz]
            columns[K].append(conductivity(value))
    grid = columns["temperature_K"]
    require(2 <= len(grid) <= MAX_POINTS and all(b > a for a,b in zip(grid,grid[1:])),
            "材料表需要 2–100 个按温度升序排列的完整数据行")
    require(sha_file(path) == before, "原材料表在导入过程中有变动")
    return columns, {"path":str(path),"sha256":before,"sheet":sheet,"original_temperature_unit":t[-1]}


def with_table(original, directory, material, path, *, sheet=None, effective_density=False):
    from copy import deepcopy

    doc = deepcopy(original)
    table,evidence = import_table(path,sheet=sheet)
    cards = project.material_cards(doc,directory)
    require(material in cards,"项目没有选择的材料编号")
    raw = cards[material]["thermal"]
    interval = [table["temperature_K"][0],table["temperature_K"][-1]]
    old = raw["valid_T_K"]
    require(old[0]<=interval[0]<interval[1]<=old[1],"导入表只能在已有材料有效温区内生效。扩展温区须提供材料依据")
    require(not effective_density or DENS in table,"有效固定体积温变密度需要密度列")
    raw.update(valid_T_K=interval,temperature_table=table)
    if effective_density:
        raw["density_basis"] = FIXED_VOLUME
    cards[material]["thermal_table_evidence"] = evidence
    doc["materials"] = list(cards.values())
    return doc
