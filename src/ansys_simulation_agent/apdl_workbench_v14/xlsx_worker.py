"""Isolate the optional Excel dependency from the solver runtime."""

from io import BytesIO
import json
import sys

from openpyxl import Workbook, load_workbook
from openpyxl.cell import WriteOnlyCell


def read(path, sheet):
    book = load_workbook(path,read_only=True,data_only=False,keep_links=False)
    try:
        if not sheet and len(book.sheetnames)!=1:
            raise ValueError("多工作表文件请明确指定材料表的工作表名称")
        active = book[sheet or book.sheetnames[0]]
        active.reset_dimensions()
        records = []
        for row in active.iter_rows():
            if len(records)>=110 or len(row)>12:
                raise ValueError("材料工作表的可读范围超过 110 行或 12 列")
            if any(cell.data_type in {"f","e"} for cell in row):
                raise ValueError("请先将公式另存为数值并修复 Excel 错误单元格")
            records.append([cell.value for cell in row])
        width = len(records[0]) if records else 0
        return [row+[None]*(width-len(row)) for row in records]
    finally:
        book.close()


def write(tables):
    book = Workbook(write_only=True)
    for title,rows in tables.items():
        sheet = book.create_sheet(title)
        sheet.freeze_panes = "A2"
        for row in rows:
            cells = []
            for value in row:
                if isinstance(value,str):
                    cell = WriteOnlyCell(sheet,value=value)
                    cell.data_type = "s"
                    cells.append(cell)
                else:
                    cells.append(value)
            sheet.append(cells)
    stream = BytesIO()
    book.save(stream)
    return stream.getvalue()


if __name__=="__main__":
    if sys.argv[1]=="read":
        print(json.dumps(read(*sys.argv[2:]),ensure_ascii=False,allow_nan=False))
    else:
        sys.stdout.buffer.write(write(json.load(sys.stdin)))
