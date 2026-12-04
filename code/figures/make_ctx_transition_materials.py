# -*- coding: utf-8 -*-
"""Format observable CTX/speed transition regression results."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

ROOT = Path(r"E:\ZHY\code\AssociativeModel")
OUT = Path(r"E:\ZHY\other\博资开题考\转硕\硕士论文模板\00_最终论文\周老师第5点_时间相关性_待审\状态转换回归")
DATA = OUT / "data"; TAB = OUT / "tables"; FIG = OUT / "figures"
CONDS = ["3g-1gNa-1h", "3g-1gNa-4h", "1gNa-end(8x)"]
LABEL = {"3g-1gNa-1h": "1 h", "3g-1gNa-4h": "4 h", "1gNa-end(8x)": "8 h"}
MLAB = {"Real HMM": "真实 HMM", "KRW-switch": "KRW-switch"}

rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False
rcParams["pdf.fonttype"] = 42
rcParams["ps.fonttype"] = 42


def stars(p):
    if p < 0.001: return "***"
    if p < 0.01: return "**"
    if p < 0.05: return "*"
    if p < 0.10: return "†"
    return ""


def main():
    d = pd.read_csv(ROOT / "Fitting" / "ctx_transition_test.csv")
    d = d[d.kind == "entry"].copy()
    d.to_csv(DATA / "ctx_transition_entry.csv", index=False)
    rows = []
    for c in CONDS:
        for m in ["Real HMM", "KRW-switch"]:
            r = d[(d.condition == c) & (d.model == m)].iloc[0]
            rows.append(f"{LABEL[c]} & {MLAB[m]} & {int(r.n)} & "
                        f"{r.b_ctx:.3f}{stars(r.p_ctx)} ({r.se_ctx:.3f}) & "
                        f"{r.b_speed:.3f}{stars(r.p_speed)} ({r.se_speed:.3f}) \\\\")
        if c != CONDS[-1]:
            rows.append("\\addlinespace")
    tex = r"""\begin{table}[htbp]
  \typetable
  \footnotesize
  \setlength{\tabcolsep}{4pt}
  \centering
  \caption{PR 进入概率对 CTX 与速度的回归}
  \label{tab:ctx-transition}
  \begin{tabular}{@{}llccc@{}}
    \toprule
    条件 & 模型 & 帧数 & CTX 系数 & 速度系数 \\
    \midrule
""" + "\n".join("    " + r for r in rows) + r"""
    \bottomrule
  \end{tabular}
  \par\vspace{10pt}
  \noindent\begin{minipage}{\linewidth}
  \footnotesize 注：因变量为 $P(\mathrm{PR}_{t+1}=1\mid \mathrm{PR}_t=0)$；CTX 与速度均按数据集内 z-score 标准化，系数为 logit 尺度上的标准化系数，括号内为按个体聚类的标准误。$^{***}p<0.001$，$^{**}p<0.01$，$^{*}p<0.05$，$^{\dagger}p<0.10$。\par
  \end{minipage}
\end{table}
"""
    (TAB / "tab_ctx_transition.tex").write_text(tex, encoding="utf-8")
    print(tex)

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), sharex=True)
    x = np.arange(len(CONDS)); w = 0.34
    colors = {"Real HMM": "#4D4D4D", "KRW-switch": "#6A3D9A"}
    for ax, col, lab in zip(axes, ["b_ctx", "b_speed"], ["CTX 系数", "速度系数"]):
        for i, m in enumerate(["Real HMM", "KRW-switch"]):
            sub = d[d.model == m]
            vals = [sub[sub.condition == c][col].iloc[0] for c in CONDS]
            errs = [sub[sub.condition == c][col.replace("b_", "se_")].iloc[0] for c in CONDS]
            ax.bar(x + (i - 0.5) * w, vals, w, yerr=errs, capsize=2, label=MLAB[m],
                   color=colors[m], edgecolor="white", linewidth=0.3)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels([LABEL[c] for c in CONDS])
        ax.set_ylabel("标准化 logit 系数"); ax.set_title(lab, fontsize=9)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig_ctx_transition.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_ctx_transition.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
