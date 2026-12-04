# -*- coding: utf-8 -*-
"""Combine value-state ablation and real-PR comparison figures."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

OUT = Path(r"E:\ZHY\other\博资开题考\转硕\硕士论文模板\00_最终论文\审阅版\figures\value_state_analysis")
CONDS = ["3g-1gNa-1h", "3g-1gNa-4h", "1gNa-end(8x)"]
LABEL = {"3g-1gNa-1h": "1 h", "3g-1gNa-4h": "4 h", "1gNa-end(8x)": "8 h"}
COL = {"real90": "#4D4D4D", "real95": "#A6A6A6", "full": "#6A3D9A", "noint": "#CAB2D6",
       "noval": "#BDBDBD", "rw": "#1F78B4"}

rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False
rcParams["pdf.fonttype"] = 42
rcParams["ps.fonttype"] = 42
rcParams["font.size"] = 9

summary = pd.read_csv(OUT / "value_state_summary.csv")
real = pd.read_csv(OUT / "real_pr_proxy_summary.csv")
params = pd.read_csv(r"E:\ZHY\code\AssociativeModel\Fitting\SingleConc_resultsV13_CV_features\ALL_CONDITIONS_results.csv")


def val(model, cond, col):
    r = summary[(summary.model == model) & (summary.condition == cond)]
    return float(r[col].iloc[0]) if len(r) else np.nan


def err(model, cond, col):
    r = summary[(summary.model == model) & (summary.condition == cond)]
    return float(r[col + "_sem"].iloc[0]) if len(r) else 0.0


def real_val(cond, q, col):
    r = real[(real.condition == cond) & (real.threshold_q == q)]
    return float(r[col].iloc[0]) if len(r) else np.nan


# Figure 1: state ablation + coupling parameters
fig = plt.figure(figsize=(9.2, 7.2))
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.95], hspace=0.42, wspace=0.28)
ax = fig.add_subplot(gs[0, :])
x = np.arange(len(CONDS))
w = 0.26
series = [("KRW_switch_full", "全模型", COL["full"]),
          ("KRW_switch_no_interaction", "去掉交互项", COL["noint"]),
          ("KRW_switch_no_value", "去掉价值项", COL["noval"])]
for i, (m, lab, c) in enumerate(series):
    v = [val(m, cond, "state_pr_fraction") for cond in CONDS]
    e = [err(m, cond, "state_pr_fraction") for cond in CONDS]
    ax.bar(x + (i - 1) * w, v, w, yerr=e, capsize=2, label=lab, color=c, edgecolor="white", linewidth=0.3)
ax.set_xticks(x)
ax.set_xticklabels([LABEL[c] for c in CONDS])
ax.set_ylabel("模型状态中 PR 时间占比")
ax.set_title("(a) 价值项消融", fontsize=10)
ax.legend(frameon=False, fontsize=8, ncol=3)

for j, (pcol, ptitle) in enumerate([("a_reward", "(b) 奖励主效应 $a_{reward}$"),
                                   ("a_interaction", "(c) 奖励—偏离交互 $a_{interaction}$")]):
    ax = fig.add_subplot(gs[1, j])
    w2 = 0.36
    for i, m in enumerate(["KRW_switch", "RW_switch"]):
        v = []
        for cond in CONDS:
            r = params[(params.condition == cond) & (params.model == m)]
            v.append(float(r[pcol].iloc[0]) if len(r) else np.nan)
        ax.bar(x + (i - 0.5) * w2, v, w2, label=m.replace("_", "-"), color=[COL["full"], COL["rw"]][i],
               edgecolor="white", linewidth=0.3)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL[c] for c in CONDS])
    ax.set_ylabel("$" + pcol + "$")
    ax.set_title(ptitle, fontsize=9)
    ax.legend(frameon=False, fontsize=8)
fig.savefig(OUT / "fig_value_state_ablation.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig_value_state_ablation.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Figure 2: real proxy vs model: fraction, rate, duration
fig = plt.figure(figsize=(9.2, 7.2))
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.95], hspace=0.42, wspace=0.28)
metrics = [
    ("real_pr_fraction", "state_pr_fraction", "PR 时间占比", gs[0, :]),
    ("real_pr_events_per_min", "state_pr_events_per_min", "PR 事件率（次/分钟）", gs[1, 0]),
    ("real_pr_duration_s", "state_pr_duration_s", "PR 持续时间（s）", gs[1, 1]),
]
for k, (rcol, mcol, ylab, gsp) in enumerate(metrics):
    ax = fig.add_subplot(gsp)
    w = 0.2
    vals = [
        ("真实 q90", [real_val(c, 90, rcol) for c in CONDS], COL["real90"]),
        ("真实 q95", [real_val(c, 95, rcol) for c in CONDS], COL["real95"]),
        ("KRW 全模型", [val("KRW_switch_full", c, mcol) for c in CONDS], COL["full"]),
        ("KRW 无价值", [val("KRW_switch_no_value", c, mcol) for c in CONDS], "#D9C2E8"),
    ]
    for i, (lab, v, c) in enumerate(vals):
        ax.bar(x + (i - 1.5) * w, v, w, label=lab, color=c, edgecolor="white", linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL[c] for c in CONDS])
    ax.set_ylabel(ylab)
    ax.set_title(f"({chr(97+k)}) {ylab}", fontsize=9)
    if k == 0:
        ax.legend(frameon=False, fontsize=8, ncol=4)
fig.savefig(OUT / "fig_pr_real_model.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig_pr_real_model.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("saved")
