# -*- coding: utf-8 -*-
"""Export the figure/table traceability manifest as an Excel workbook.

Run from the repository root:
    python traceability/export_excel.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import xlsxwriter

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "TRACEABILITY.csv"
OUT = ROOT / "THESIS_FIGURE_TABLE_TRACEABILITY.xlsx"

df = pd.read_csv(CSV, encoding="utf-8-sig")
df["type"] = df["type"].str.strip().str.lower()


def split_derived(text: str):
    parts = [p.strip() for p in str(text).split(";") if p.strip() and p.strip() != "none"]
    refs = [p for p in parts if p.startswith("figures/reference/")]
    rest = [p for p in parts if not p.startswith("figures/reference/")]
    return "; ".join(refs), "; ".join(rest)


workbook = xlsxwriter.Workbook(OUT)
workbook.set_properties({
    "title": "论文图表—代码—原始数据对照表",
    "subject": "Master thesis figure/table traceability",
    "author": "张含玥",
})

title_fmt = workbook.add_format({
    "bold": True, "font_size": 14, "font_color": "#FFFFFF",
    "bg_color": "#1F3864", "align": "left", "valign": "vcenter",
    "border": 0,
})
header_fmt = workbook.add_format({
    "bold": True, "font_size": 10, "font_color": "#FFFFFF",
    "bg_color": "#2E6FB5", "align": "center", "valign": "vcenter",
    "text_wrap": True, "border": 1, "border_color": "#D9E2EC",
})
cell_fmt = workbook.add_format({
    "font_size": 9, "valign": "top", "text_wrap": True,
    "border": 1, "border_color": "#D9E2EC",
})
cell_alt = workbook.add_format({
    "font_size": 9, "valign": "top", "text_wrap": True,
    "border": 1, "border_color": "#D9E2EC", "bg_color": "#F5F9FD",
})
note_fmt = workbook.add_format({
    "font_size": 10, "valign": "top", "text_wrap": True,
})

# ---------------- figure sheet ----------------
fig = df[df["type"] == "figure"].copy()
ws = workbook.add_worksheet("图-代码-数据")
ws.set_column("A:A", 8)
ws.set_column("B:B", 32)
ws.set_column("C:C", 40)
ws.set_column("D:D", 54)
ws.set_column("E:E", 54)
ws.set_column("F:F", 52)
ws.set_column("G:G", 32)
ws.merge_range("A1:G1", "论文图—代码—原始数据对照表（共 25 幅图）", title_fmt)
ws.set_row(0, 28)
headers = ["图号", "图内容", "论文图文件", "GitHub 代码", "派生数据/结果", "原始数据", "备注"]
for c, h in enumerate(headers):
    ws.write(1, c, h, header_fmt)
ws.set_row(1, 32)
row = 2
for i, (_, r) in enumerate(fig.iterrows()):
    ref, rest = split_derived(r["derived_data"])
    values = [
        r["id"], r["title"], ref or "—", r["code"], rest or "—",
        "—" if str(r["raw_data"]).strip() == "none" else r["raw_data"],
        "" if str(r["notes"]).strip() == "none" else r["notes"],
    ]
    fmt = cell_fmt if i % 2 == 0 else cell_alt
    ws.set_row(row, 82)
    for c, v in enumerate(values):
        ws.write(row, c, v, fmt)
    row += 1
ws.freeze_panes(2, 0)
ws.autofilter(1, 0, row - 1, len(headers) - 1)

# ---------------- table sheet ----------------
tab = df[df["type"] == "table"].copy()
ws = workbook.add_worksheet("表-代码-数据")
ws.set_column("A:A", 8)
ws.set_column("B:B", 34)
ws.set_column("C:C", 56)
ws.set_column("D:D", 56)
ws.set_column("E:E", 52)
ws.set_column("F:F", 34)
ws.merge_range("A1:F1", "论文表—代码—原始数据对照表（共 17 张表）", title_fmt)
ws.set_row(0, 28)
headers = ["表号", "表内容", "GitHub 代码/生成脚本", "派生数据/结果", "原始数据", "备注"]
for c, h in enumerate(headers):
    ws.write(1, c, h, header_fmt)
ws.set_row(1, 32)
row = 2
for i, (_, r) in enumerate(tab.iterrows()):
    values = [
        r["id"], r["title"], r["code"],
        "—" if str(r["derived_data"]).strip() == "none" else r["derived_data"],
        "—" if str(r["raw_data"]).strip() == "none" else r["raw_data"],
        "" if str(r["notes"]).strip() == "none" else r["notes"],
    ]
    fmt = cell_fmt if i % 2 == 0 else cell_alt
    ws.set_row(row, 82)
    for c, v in enumerate(values):
        ws.write(row, c, v, fmt)
    row += 1
ws.freeze_panes(2, 0)
ws.autofilter(1, 0, row - 1, len(headers) - 1)

# ---------------- notes sheet ----------------
ws = workbook.add_worksheet("路径说明")
ws.set_column("A:A", 20)
ws.set_column("B:B", 110)
ws.write(0, 0, "项目", header_fmt)
ws.write(0, 1, "说明", header_fmt)
notes = [
    ("GitHub release", r"E:\ZHY\code\AssociativeModel\github_release"),
    ("派生结果", r"results/v13、results/validation（已上传）"),
    ("原始数据", r"E:\ZHY\code\AssociativeModel\cal\experimental data\<1g-1h|1g-4h|1g-end|5g-1h|5g-4h|5g-end>\**\*_second_clear.csv（另需 *_rectangle_info.csv）"),
    ("打包数据", "condition_dict.pkl（约 15 GB，未上传；schema 见 data/README.md）"),
    ("数据流", "RAW tracking CSV → SaveFeatures.py → condition_dict.pkl → DistributionOverlapDecision.py → V13 results → validation/figures"),
    ("manual 含义", "手工绘制的示意图或概念表；没有绘图/计算代码，也没有数值型原始数据。"),
    ("第 2 章图", "图 2.2–2.5 的最终版由原始数据和手工排版组成；make_ch2_real_figs.py 复现数据面板，不保证逐像素复现最终版。"),
    ("图 3.11–3.15", "价值消融、HMM、状态运动学和转换回归；输入数据在 results/validation，原始轨迹回到 condition_dict.pkl。"),
    ("表 3.5", "KRW non-switch 行由 nonswitch_pr_validation.py 生成，输出 results/validation/nonswitch_validation_summary.csv。"),
]
for i, (a, b) in enumerate(notes, start=1):
    ws.set_row(i, 42)
    ws.write(i, 0, a, cell_fmt)
    ws.write(i, 1, b, note_fmt)

workbook.close()
print("saved", OUT)
print("figures", len(fig), "tables", len(tab))
