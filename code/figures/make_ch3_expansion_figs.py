# -*- coding: utf-8 -*-
"""Additional Chapter 3 figures (Chinese, SimSun) from the V13 results.

Outputs
-------
fig3_fold_loss            : per-fold held-out loss, 4 models x 3 conditions
fig3_loss_decomposition   : weighted Wasserstein terms + CTX mean penalty
fig3_capture_heatmap      : per-feature group-difference capture, 4 main models
fig3_p_high_scan          : analytic target-selection probability for 8 h
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb, to_hex
from matplotlib.patches import Patch

V13 = Path(r"E:\ZHY\other\博资开题考\转硕\硕士论文模板\代码与结果\SingleConc_resultsV13_CV_features")
V13A = Path(r"E:\ZHY\other\博资开题考\转硕\硕士论文模板\代码与结果\SingleConc_resultsV13_analysis")
OUT = Path(r"E:\ZHY\other\博资开题考\转硕\硕士论文模板\初稿\硕士论文-latex (3)\figures")
OUT.mkdir(parents=True, exist_ok=True)

COND_ORDER = ["3g-1gNa-1h", "3g-1gNa-4h", "1gNa-end(8x)"]
COND_LABEL = {"3g-1gNa-1h": "1 h", "3g-1gNa-4h": "4 h", "1gNa-end(8x)": "8 h"}
MODEL_ORDER = ["RW", "RW_switch", "KRW", "KRW_switch"]
MODEL_LABEL = {"RW": "RW", "RW_switch": "RW-switch", "KRW": "KRW", "KRW_switch": "KRW-switch"}
MODEL_COLOR = {
    "RW": "#ACD2E5",
    "RW_switch": "#FDD7B0",
    "KRW": "#8981BC",
    "KRW_switch": "#C7C7C7",
}


def darken(hex_color: str, factor: float = 0.72) -> str:
    r, g, b = to_rgb(hex_color)
    return to_hex((r * factor, g * factor, b * factor))


MODEL_EDGE = {m: darken(c, 0.62) for m, c in MODEL_COLOR.items()}
MODEL_TEXT = {m: darken(c, 0.38) for m, c in MODEL_COLOR.items()}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["SimSun"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "grid.color": "#EEEEEE",
    "grid.linewidth": 0.45,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 300,
    "savefig.dpi": 600,
})


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=600)
    plt.close(fig)
    print("saved", name)


def tidy(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.grid(axis=grid_axis, zorder=0)
    ax.set_axisbelow(True)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.55)
        ax.spines[side].set_color("#555555")


# --------------------------------------------------------------------------
# 1. per-fold held-out loss
# --------------------------------------------------------------------------
def fig_fold_loss() -> None:
    folds = pd.read_csv(V13 / "cross_validation" / "CV_ALL_FOLDS_results.csv")
    folds = folds[folds["split"] == "test"].copy()

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55), sharey=True)
    rng = np.random.default_rng(20261104)
    for ax, cond in zip(axes, COND_ORDER):
        sub = folds[folds["condition"] == cond]
        data = [sub.loc[sub["model"] == m, "data_loss"].to_numpy() for m in MODEL_ORDER]
        positions = np.arange(1, len(MODEL_ORDER) + 1)
        bp = ax.boxplot(
            data, positions=positions, widths=0.52, patch_artist=True,
            showfliers=False, whis=(0, 100),
            medianprops=dict(color="#333333", lw=1.0),
            whiskerprops=dict(color="#666666", lw=0.7),
            capprops=dict(color="#666666", lw=0.7),
            boxprops=dict(lw=0.7),
        )
        for patch, m in zip(bp["boxes"], MODEL_ORDER):
            patch.set_facecolor(MODEL_COLOR[m])
            patch.set_edgecolor(MODEL_EDGE[m])
            patch.set_alpha(0.85)
        for pos, vals, m in zip(positions, data, MODEL_ORDER):
            jitter = rng.uniform(-0.12, 0.12, size=len(vals))
            ax.scatter(pos + jitter, vals, s=9, color=MODEL_EDGE[m], zorder=3,
                       linewidths=0.0, alpha=0.9)
        ax.set_xticks(positions)
        ax.set_xticklabels([MODEL_LABEL[m] for m in MODEL_ORDER], rotation=18, ha="right")
        ax.set_title(COND_LABEL[cond], pad=4)
        tidy(ax)
    axes[0].set_ylabel("5 折留出损失")
    axes[0].set_ylim(1.3, 5.1)
    handles = [Patch(facecolor=MODEL_COLOR[m], edgecolor=MODEL_EDGE[m], label=MODEL_LABEL[m])
               for m in MODEL_ORDER]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.06), handlelength=1.2, columnspacing=1.6)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig3_fold_loss")


# --------------------------------------------------------------------------
# 2. loss decomposition
# --------------------------------------------------------------------------
def fig_loss_decomposition() -> None:
    folds = pd.read_csv(V13 / "cross_validation" / "CV_ALL_FOLDS_results.csv")
    folds = folds[folds["split"] == "test"]
    comps = [
        ("comp_weighted_CTX", "CTX", "#4F5D8A"),
        ("comp_weighted_abs_agl_velocity", "角速度绝对值", "#7F93B8"),
        ("comp_weighted_agl_velocity", "角速度", "#B3C2DA"),
        ("comp_weighted_mean_dist_to_midline", "离中线距离", "#D8C3A0"),
        ("comp_weighted_net_displacement", "净位移", "#EADCC3"),
        ("comp_CTX_mean_penalty", "CTX 均值惩罚", "#B86B5C"),
    ]
    mean = folds.groupby(["condition", "model"])[[c for c, _, _ in comps]].mean()

    fig, ax = plt.subplots(figsize=(7.0, 3.05))
    x = np.arange(len(COND_ORDER))
    width = 0.19
    offsets = np.linspace(-1.5 * width, 1.5 * width, len(MODEL_ORDER))
    for off, m in zip(offsets, MODEL_ORDER):
        bottom = np.zeros(len(COND_ORDER))
        for col, label, color in comps:
            vals = np.array([mean.loc[(c, m), col] for c in COND_ORDER])
            ax.bar(x + off, vals, width=width * 0.92, bottom=bottom,
                   color=color, edgecolor="white", linewidth=0.35,
                   label=label if m == MODEL_ORDER[0] else None, zorder=3)
            bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels([])
    for xi, c in zip(x, COND_ORDER):
        ax.text(xi, 4.52, COND_LABEL[c], ha="center", va="bottom", fontsize=8.5,
                color="#333333")
    ax.set_ylabel("损失分量（5 折均值）")
    tidy(ax)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, 1.10), handlelength=1.0, columnspacing=0.9)
    # model labels under each group
    for xi, c in zip(x, COND_ORDER):
        for off, m in zip(offsets, MODEL_ORDER):
            ax.text(xi + off, -0.065, MODEL_LABEL[m].replace("-", "-\n"),
                    ha="center", va="top", fontsize=6.2, color=MODEL_TEXT[m],
                    transform=ax.get_xaxis_transform())
    ax.set_ylim(0, 4.85)
    fig.tight_layout()
    save(fig, "fig3_loss_decomposition")


# --------------------------------------------------------------------------
# 3. per-feature capture heatmap (V13, four main models)
# --------------------------------------------------------------------------
def fig_capture_heatmap() -> None:
    df = pd.read_csv(V13A / "GROUP_DIFFERENCE_CAPTURE_BY_FEATURE.csv")
    feats = ["mean_CTX", "mean_abs_agl_velocity", "net_displacement", "mean_dist_to_midline"]
    feat_label = ["CTX", "角速度绝对值", "净位移", "离中线距离"]
    mat = (df.pivot(index="model", columns="feature", values="capture_score")
             .loc[MODEL_ORDER, feats].to_numpy(dtype=float))

    cmap = LinearSegmentedColormap.from_list("cap", ["#F5F2FA", "#B9A8D8", "#5E4FA2"])
    fig, ax = plt.subplots(figsize=(5.4, 2.55))
    im = ax.imshow(mat, cmap=cmap, vmin=0.6, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(feats)))
    ax.set_xticklabels(feat_label)
    ax.set_yticks(range(len(MODEL_ORDER)))
    ax.set_yticklabels([MODEL_LABEL[m] for m in MODEL_ORDER])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=7,
                    color="white" if val > 0.86 else "#333333")
    ax.set_xticks(np.arange(-0.5, len(feats), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(MODEL_ORDER), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("捕捉分数", fontsize=7.5)
    cbar.ax.tick_params(labelsize=6.5)
    cbar.outline.set_linewidth(0.4)
    fig.tight_layout()
    save(fig, "fig3_capture_heatmap")


# --------------------------------------------------------------------------
# 6. analytic target-selection probability, 8 h final fit
# --------------------------------------------------------------------------
def fig_p_high_scan() -> None:
    from scipy.special import ndtr as phi

    diff = np.linspace(-0.2, 1.2, 220)
    c2 = np.linspace(0.05, 4.0, 220)
    dgrid, cgrid = np.meshgrid(diff, c2)
    p = phi(dgrid / np.sqrt(1e-12 + cgrid ** 2))

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.65))
    ax = axes[0]
    cmap = LinearSegmentedColormap.from_list("p", ["#F7F7F7", "#C7B8DF", "#5E4FA2"])
    im = ax.pcolormesh(dgrid, cgrid, p, cmap=cmap, shading="auto", vmin=0, vmax=1)
    ax.scatter([1.2254 - 1.1049], [2.09923], s=26, facecolor="white",
               edgecolor="#B22222", linewidth=0.9, zorder=4)
    ax.annotate("8 h 拟合值\n(0.12, 2.10)", xy=(0.1205, 2.099), xytext=(0.46, 3.25),
                fontsize=6.4, color="#333333",
                arrowprops=dict(arrowstyle="-", lw=0.6, color="#555555"))
    ax.set_xlabel("价值均值差 $w_2-w_1$")
    ax.set_ylabel("高盐价值标准差 $c_2$")
    ax.set_title("（a）选择概率随均值差与不确定性的变化", pad=4)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("$P(\\mathrm{high})$", fontsize=7)
    cbar.ax.tick_params(labelsize=6.5)
    cbar.outline.set_linewidth(0.4)

    ax = axes[1]
    cvals = np.linspace(0.05, 4.0, 300)
    for d, ls in [(0.12, "-"), (0.5, "--"), (1.0, ":")]:
        ax.plot(cvals, phi(d / cvals), lw=1.0, ls=ls, color="#5E4FA2",
                label=f"$w_2-w_1={d}$")
    ax.axhline(0.5, color="#999999", lw=0.6, ls="-.")
    ax.axvline(2.099, color="#B22222", lw=0.7, ls="--")
    ax.scatter([2.099], [0.5229], s=20, color="#B22222", zorder=4)
    ax.set_xlabel("高盐价值标准差 $c_2$（$c_1\\approx0$）")
    ax.set_ylabel("$P(\\mathrm{high})$")
    ax.set_ylim(0.45, 1.02)
    ax.set_xlim(0, 4.0)
    ax.set_title("（b）固定均值差时的概率曲线", pad=4)
    ax.legend(frameon=False, loc="lower right", handlelength=1.4)
    tidy(ax, "both")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig3_p_high_scan")


# --------------------------------------------------------------------------
# 7. real vs model Cliff's delta
# --------------------------------------------------------------------------
def fig_cliffs_delta() -> None:
    from scipy.stats import pearsonr

    df = pd.read_csv(V13A / "PAIRWISE_GROUP_STATS.csv")
    real = (df[df["model"] == "Real Data"][["feature", "condition_a", "condition_b",
                                            "cliffs_delta_b_minus_a"]]
            .rename(columns={"cliffs_delta_b_minus_a": "realv"}))
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.25), sharex=True, sharey=True)
    for ax, m in zip(axes, MODEL_ORDER):
        sub = (df[df["model"] == m][["feature", "condition_a", "condition_b",
                                     "cliffs_delta_b_minus_a"]]
               .rename(columns={"cliffs_delta_b_minus_a": "mod"}))
        j = real.merge(sub, on=["feature", "condition_a", "condition_b"])
        x = j["realv"].to_numpy()
        y = j["mod"].to_numpy()
        ax.plot([-1.05, 1.05], [-1.05, 1.05], color="#999999", lw=0.7, ls="--", zorder=1)
        ax.axhline(0, color="#CCCCCC", lw=0.5, zorder=0)
        ax.axvline(0, color="#CCCCCC", lw=0.5, zorder=0)
        ax.scatter(x, y, s=16, color=MODEL_COLOR[m], edgecolor=MODEL_EDGE[m],
                   linewidth=0.5, alpha=0.9, zorder=3)
        r = pearsonr(x, y)[0]
        mae = float(np.mean(np.abs(x - y)))
        ax.text(0.04, 0.96, f"$r$={r:.2f}\nMAE={mae:.2f}", transform=ax.transAxes,
                ha="left", va="top", fontsize=6.2, color="#333333")
        ax.set_title(MODEL_LABEL[m], pad=4)
        ax.set_xlim(-1.08, 1.08)
        ax.set_ylim(-1.08, 1.08)
        ax.set_aspect("equal")
        tidy(ax, "both")
    axes[0].set_ylabel("模型 Cliff's $\\delta$")
    axes[1].set_xlabel("真实数据 Cliff's $\\delta$")
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig3_cliffs_delta")


# --------------------------------------------------------------------------
# 8. per-worm net displacement distributions
# --------------------------------------------------------------------------
def fig_net_displacement() -> None:
    df = pd.read_csv(V13A / "PER_WORM_FEATURE_TABLE.csv")
    groups = ["Real Data"] + MODEL_ORDER
    label = {"Real Data": "真实", **MODEL_LABEL}
    color = {"Real Data": "#4A4A4A", **MODEL_COLOR}
    edge = {"Real Data": "#2F2F2F", **MODEL_EDGE}

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.8), sharey=True)
    rng = np.random.default_rng(20261104)
    for ax, cond in zip(axes, COND_ORDER):
        sub = df[df["condition"] == cond]
        data = [sub.loc[sub["model"] == g, "net_displacement"].to_numpy() for g in groups]
        parts = ax.violinplot(data, positions=np.arange(1, len(groups) + 1),
                              widths=0.62, showextrema=False, showmedians=False)
        for body, g in zip(parts["bodies"], groups):
            body.set_facecolor(color[g])
            body.set_edgecolor(edge[g])
            body.set_alpha(0.55)
            body.set_linewidth(0.5)
        bp = ax.boxplot(data, positions=np.arange(1, len(groups) + 1),
                        widths=0.12, patch_artist=True, showfliers=False,
                        medianprops=dict(color="#222222", lw=0.9),
                        whiskerprops=dict(color="#555555", lw=0.5),
                        capprops=dict(color="#555555", lw=0.5),
                        boxprops=dict(facecolor="white", edgecolor="#555555", lw=0.5))
        ax.set_xticks(np.arange(1, len(groups) + 1))
        ax.set_xticklabels([label[g] for g in groups], rotation=22, ha="right")
        ax.set_title(COND_LABEL[cond], pad=4)
        tidy(ax)
    axes[0].set_ylabel("净位移（像素）")
    axes[0].set_ylim(-30, 1800)
    fig.tight_layout(w_pad=0.9)
    save(fig, "fig3_net_displacement")



if __name__ == "__main__":
    fig_fold_loss()
    fig_loss_decomposition()
    fig_capture_heatmap()
    fig_p_high_scan()
    fig_cliffs_delta()
    fig_net_displacement()
