"""Bounded XLSX exchange with the installed portable Python environment."""

import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

from ansys_simulation_agent import storage
from ansys_simulation_agent.apdl_platform_phase3.history import require
from ansys_simulation_agent.apdl_workbench import project


SCRIPT = Path(__file__).with_name("xlsx_worker.py")
DEFAULT = Path(sys.executable)


def excel_call(*args, payload=None):
    from importlib.util import find_spec

    configured = os.getenv("APDL_WORKBENCH_XLSX_PYTHON")
    exe = Path(configured) if configured else DEFAULT
    require(configured or find_spec("openpyxl"),"Install openpyxl or choose an Excel Python environment")
    require(exe.is_file(),"Excel 需要已安装 openpyxl 的便携 Python，可设置 APDL_WORKBENCH_XLSX_PYTHON")
    policy = storage.storage_paths()
    work = policy.project_temp_root
    work.mkdir(parents=True,exist_ok=True)
    environment = os.environ | {key:str(work) for key in ("TEMP","TMP","TMPDIR")}
    completed = subprocess.run([str(exe),"-I","-B","-X","utf8",str(SCRIPT),*map(str,args)],
        input=json.dumps(payload,ensure_ascii=False,allow_nan=False).encode("utf-8") if payload is not None else b"",
        cwd=work,env=environment,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=90,
        creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    if completed.returncode:
        error = completed.stderr.decode("utf-8").strip().splitlines()
        raise ValueError(error[-1] if error else "Excel 导入或导出失败")
    return completed.stdout


def read(path, sheet=None):
    path = Path(path).resolve(strict=True)
    require(path.drive.upper()==__import__("ansys_simulation_agent.portable",fromlist=["DRIVE"]).DRIVE and path.suffix.lower()==".xlsx" and path.stat().st_size<=8<<20,
            "请在 工作区所在卷选择小于 8 MiB 的 Excel 材料表")
    with ZipFile(path) as workbook:
        parts = workbook.infolist()
        require(len(parts)<=1000 and sum(p.file_size for p in parts)<=32<<20,"Excel 材料表解包尺寸超限")
    return json.loads(excel_call("read",path,sheet or ""))


def write(path, sheets):
    target = project.output_directory(path)
    require(target.suffix.lower()==".xlsx" and not target.exists(),"请选择新的 .xlsx 保存路径")
    require(sheets and sum(len(rows) for rows in sheets.values())<=200_000,"请分批导出 Excel 历程")
    raw = excel_call("write",payload=sheets)
    require(raw.startswith(b"PK") and len(raw)<=32<<20,"Excel 输出格式或大小异常")
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open("xb") as stream:
        stream.write(raw)
    return target
