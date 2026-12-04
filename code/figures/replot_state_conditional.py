# -*- coding: utf-8 -*-
"""Replot state-conditional |angular velocity| from the summary CSV."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

OUT = Path(r"E:\ZHY\other\博资开题考\转硕\硕士论文模板\00_最终论文\周老师第5点_时间相关性_待审\状态条件运动学")
S = pd.read_csv(OUT / "data" / "state_conditional_summary.csv")
CONDS = ["3g-1gNa-1h", "3g-1gNa-4h", "1gNa-end(8x)"]
LABEL = {"3g-1gNa-1h": "1 h", "3g-1gNa-4h": "4 h", "1gNa-end(8x)": "8 h"}
COLORS = {"Real HMM": ["#BDBDBD", "#4D4D4D"], "KRW-switch": ["#CAB2D6", "#6A3D9A"]}

rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False
rcParams["pdf.fonttype"] = 42
rcParams["ps.fonttype"] = 42


def main():
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), sharey=True)
    labels = ["非 PR", "PR", "非 PR", "PR"]
    for ax, cond in zip(axes, CONDS):
        for k, model in enumerate(["Real HMM", "KRW-switch"]):
            r = S[(S.condition == cond) & (S.model == model)].iloc[0]
            vals = [r.agl0, r.agl1]
            errs = [r.agl0_sem, r.agl1_sem]
            ax.bar(np.arange(2) + 2 * k, vals, 0.7, yerr=errs, capsize=2,
                   color=COLORS[model], edgecolor="white", linewidth=0.3)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(labels, fontsize=7)
        ax.text(0.5, 0.97, "真实 HMM", ha="center", va="top", transform=ax.get_xaxis_transform(), fontsize=7)
        ax.text(2.5, 0.97, "KRW-switch", ha="center", va="top", transform=ax.get_xaxis_transform(), fontsize=7)
        ax.set_title(LABEL[cond], fontsize=9)
    axes[0].set_ylabel("|角速度|")
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "fig_state_conditional_agl.pdf", bbox_inches="tight")
    fig.savefig(OUT / "figures" / "fig_state_conditional_agl.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
