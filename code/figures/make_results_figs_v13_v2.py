# -*- coding: utf-8 -*-
"""Reorganized Chapter 3 result figures for the V13 fit (Chinese, SimSun).

Figures
-------
fig3_trajectory_comparison : real + four models, 3 conditions x 5 columns
fig3_loss_comparison       : final fit and 5-fold held-out loss (mean +/- SD)
fig3_feature_capture       : overall and per-feature group-difference capture
fig3_ctx_distribution      : per-worm mean CTX violins, 5 groups x 3 conditions

The real trajectory panels are cropped from the existing result PNGs
(<condition>_traj_5panel.png) so that the raw 15 GB condition_dict.pkl does
not need to be reloaded.  All model panels are redrawn from the saved
trajectory CSVs with a single, muted palette.
"""
from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import mannwhitneyu
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba, to_rgb, to_hex
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter

# --------------------------------------------------------------------------
# paths and labels
# --------------------------------------------------------------------------
BASE = Path(r"E:\ZHY\other\博资开题考\转硕\硕士论文模板\代码与结果\SingleConc_resultsV13_CV_features")
ANALYSIS = Path(r"E:\ZHY\other\博资开题考\转硕\硕士论文模板\代码与结果\SingleConc_resultsV13_analysis")
OUT = Path(r"E:\ZHY\other\博资开题考\转硕\硕士论文模板\硕士论文-latex\figures\results_v13")
OUT.mkdir(parents=True, exist_ok=True)

CONDS = ["3g-1gNa-1h", "3g-1gNa-4h", "1gNa-end(8x)"]
COND_LABEL = {"3g-1gNa-1h": "1 h", "3g-1gNa-4h": "4 h", "1gNa-end(8x)": "8 h"}
MODELS = ["RW", "RW_switch", "KRW", "KRW_switch"]
MODEL_LABEL = {"RW": "RW", "RW_switch": "RW-switch", "KRW": "KRW", "KRW_switch": "KRW-switch"}
REAL_LABEL = "真实"

# exact bar fills sampled from the loss chart in the defense PPT
MODEL_COLOR = {
    "RW": "#ACD2E5",
    "RW_switch": "#FDD7B0",
    "KRW": "#8981BC",
    "KRW_switch": "#C7C7C7",
}
REAL_COLOR = "#4A4A4A"


def darken(hex_color: str, factor: float = 0.75) -> str:
    r, g, b = to_rgb(hex_color)
    return to_hex((r * factor, g * factor, b * factor))


# darker variants for bars, thin lines and coloured text
MODEL_DARK = {m: darken(c, 0.72) for m, c in MODEL_COLOR.items()}   # bar edges
MODEL_LINE = {m: darken(c, 0.60) for m, c in MODEL_COLOR.items()}   # trajectories / violin edges
MODEL_TEXT = {m: darken(c, 0.38) for m, c in MODEL_COLOR.items()}   # titles / column labels

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["SimSun"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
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


def tidy_axis(ax: plt.Axes) -> None:
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.55)
        ax.spines[side].set_color("#555555")


# --------------------------------------------------------------------------
# 1. trajectory comparison
# --------------------------------------------------------------------------
def real_trajectory_crop(cond: str) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Crop the data area of the first (real) panel from a 5-panel result PNG."""
    p = BASE / "final_fit" / cond / f"{cond}_traj_5panel.png"
    a = np.array(Image.open(p).convert("L"))
    h, w = a.shape
    panel_w = w // 5
    sub = a[:, :panel_w]
    dark = sub < 100
    col_counts = dark.sum(axis=0)
    row_counts = dark.sum(axis=1)
    cols = np.where(col_counts > 0.60 * panel_w)[0]
    rows = np.where(row_counts > 0.60 * panel_w)[0]
    if len(cols) < 2 or len(rows) < 2:
        raise RuntimeError(f"cannot detect axes spines in {p}")
    left, right = int(cols.min()), int(cols.max())
    top, bottom = int(rows.min()), int(rows.max())
    # stay inside the spines; the original axes limits are 0-4100 and 0-3500
    crop = a[top + 2:bottom - 1, left + 2:right - 1]
    return crop, (0.0, 4100.0, 0.0, 3500.0)


def plot_trajectory_comparison() -> None:
    fig = plt.figure(figsize=(6.3, 3.95))
    gs = GridSpec(
        3, 5, figure=fig,
        left=0.075, right=0.995, top=0.905, bottom=0.105,
        wspace=0.08, hspace=0.06,
    )
    col_titles = [REAL_LABEL] + [MODEL_LABEL[m] for m in MODELS]

    for i, cond in enumerate(CONDS):
        crop, extent = real_trajectory_crop(cond)
        for j in range(5):
            ax = fig.add_subplot(gs[i, j])
            if j == 0:
                ax.imshow(
                    crop, cmap="gray", vmin=0, vmax=255, extent=extent,
                    origin="upper", interpolation="bilinear", aspect="auto", zorder=1,
                )
            else:
                m = MODELS[j - 1]
                p = BASE / "final_fit" / cond / f"{cond}_{m}_trajectories.csv"
                d = pd.read_csv(
                    p, usecols=["x", "y", "ID"],
                    dtype={"x": "float32", "y": "float32", "ID": "int16"},
                )
                for _, g in d.groupby("ID", sort=False):
                    x = g["x"].to_numpy()
                    y = g["y"].to_numpy()
                    ok = np.isfinite(x) & np.isfinite(y)
                    ax.plot(
                        x[ok][::3], y[ok][::3],
                        color=MODEL_LINE[m], lw=0.33, alpha=0.55,
                        solid_capstyle="round", rasterized=True,
                    )
                del d
                gc.collect()

            ax.set_xlim(0, 4100)
            ax.set_ylim(0, 3500)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks(np.arange(0, 4001, 500))
            ax.set_yticks(np.arange(0, 3501, 500))
            ax.xaxis.set_major_formatter(
                FuncFormatter(lambda v, _: f"{int(v)}" if int(v) % 1000 == 0 else "")
            )
            ax.yaxis.set_major_formatter(
                FuncFormatter(lambda v, _: f"{int(v)}" if int(v) % 1000 == 0 else "")
            )
            ax.tick_params(axis="both", which="major", labelsize=5.4,
                           length=1.8, width=0.4, pad=1.2)
            ax.tick_params(labelbottom=(i == 2), labelleft=(j == 0))
            ax.grid(True, color="#EEEEEE", lw=0.40)
            ax.set_axisbelow(True)
            for s in ax.spines.values():
                s.set_linewidth(0.5)
                s.set_color("#666666")
            if i == 0:
                title_color = "#333333" if j == 0 else MODEL_TEXT[MODELS[j - 1]]
                ax.set_title(col_titles[j], fontsize=8.2, pad=4, color=title_color)

    for i, cond in enumerate(CONDS):
        pos = gs[i, 0].get_position(fig)
        fig.text(
            0.020, (pos.y0 + pos.y1) / 2, COND_LABEL[cond],
            rotation=90, ha="center", va="center", fontsize=8.4,
        )

    fig.text(
        0.535, 0.008,
        "横、纵坐标均为像素；每行对应一个训练条件，每列对应真实数据或一种模型",
        ha="center", va="bottom", fontsize=6.7, color="#555555",
    )
    save(fig, "fig3_trajectory_comparison")


# --------------------------------------------------------------------------
# 2. loss comparison
# --------------------------------------------------------------------------
def load_cv_test() -> pd.DataFrame:
    frames = []
    for c in CONDS:
        p = BASE / "cross_validation" / c / f"{c}_CV_results.csv"
        d = pd.read_csv(p)
        d = d[d["split"] == "test"].copy()
        d["condition"] = c
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def plot_loss_comparison() -> None:
    allres = pd.read_csv(BASE / "final_fit" / "ALL_CONDITIONS_results.csv")
    final = allres.pivot(index="condition", columns="model", values="loss").loc[CONDS, MODELS]
    cv = load_cv_test()
    stats = (
        cv.groupby(["condition", "model"])["data_loss"]
        .agg(["mean", "std"])
        .reset_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9), sharey=True)
    x = np.arange(len(CONDS))
    width = 0.19
    offsets = (np.arange(len(MODELS)) - (len(MODELS) - 1) / 2) * width

    for j, m in enumerate(MODELS):
        vals = final[m].to_numpy()
        axes[0].bar(
            x + offsets[j], vals, width=width * 0.92,
            color=MODEL_COLOR[m], edgecolor=MODEL_DARK[m], linewidth=0.45,
            zorder=3, label=MODEL_LABEL[m],
        )
        for xi, v in zip(x + offsets[j], vals):
            axes[0].text(xi, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=5.3)

        d = stats[stats["model"] == m].set_index("condition").loc[CONDS]
        axes[1].bar(
            x + offsets[j], d["mean"].to_numpy(), width=width * 0.92,
            color=MODEL_COLOR[m], edgecolor=MODEL_DARK[m], linewidth=0.45, zorder=3,
            yerr=d["std"].to_numpy(), capsize=1.8,
            error_kw=dict(elinewidth=0.6, capthick=0.6, ecolor="#333333"),
        )
        for xi, c in zip(x + offsets[j], CONDS):
            vv = cv[(cv["condition"] == c) & (cv["model"] == m)]["data_loss"].to_numpy()
            jit = np.linspace(-0.034, 0.034, len(vv))
            axes[1].scatter(
                xi + jit, vv, s=4.5, facecolor="white",
                edgecolor=MODEL_DARK[m], linewidth=0.35, zorder=5,
            )

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([COND_LABEL[c] for c in CONDS])
        ax.set_ylim(0, 5.0)
        ax.grid(axis="y", zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0, pad=3)
        for side in ("left", "bottom"):
            ax.spines[side].set_linewidth(0.55)
            ax.spines[side].set_color("#555555")

    axes[0].set_ylabel("损失")
    axes[0].set_title("(a) 最终拟合", fontsize=8.8)
    axes[1].set_title("(b) 5 折交叉验证", fontsize=8.8)
    axes[1].text(
        0.98, 0.96, "误差线：±1 SD", transform=axes[1].transAxes,
        ha="right", va="top", fontsize=6.1, color="#555555",
    )

    handles = [
        Patch(facecolor=MODEL_COLOR[m], edgecolor=MODEL_DARK[m], label=MODEL_LABEL[m])
        for m in MODELS
    ]
    fig.legend(
        handles=handles, loc="upper center", ncol=4, frameon=False,
        bbox_to_anchor=(0.53, 1.015), fontsize=7,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91), w_pad=1.1)
    save(fig, "fig3_loss_comparison")


# --------------------------------------------------------------------------
# 3. loss-score map (model-level summary)
# --------------------------------------------------------------------------
def plot_loss_score_map() -> None:
    cv = load_cv_test()
    mean_loss = cv.groupby("model")["data_loss"].mean().loc[MODELS]
    summ = pd.read_csv(ANALYSIS / "MODEL_GROUP_CAPTURE_SUMMARY.csv").set_index("model").loc[MODELS]
    score = summ["mean_capture_score"].loc[MODELS]

    fig, ax = plt.subplots(figsize=(4.2, 3.25))
    for m in MODELS:
        ax.scatter(
            score[m], mean_loss[m], s=95,
            color=MODEL_COLOR[m], edgecolor=MODEL_DARK[m],
            linewidth=0.9, zorder=3,
        )

    label_style = {
        "RW": dict(xytext=(8, 4), ha="left", va="bottom"),
        "RW_switch": dict(xytext=(8, 4), ha="left", va="bottom"),
        "KRW": dict(xytext=(8, 4), ha="left", va="bottom"),
        "KRW_switch": dict(xytext=(-6, 5), ha="right", va="bottom"),
    }
    for m in MODELS:
        ax.annotate(
            MODEL_LABEL[m], (score[m], mean_loss[m]),
            textcoords="offset points", fontsize=8,
            color=MODEL_TEXT[m], fontweight="bold",
            **label_style[m],
        )

    ax.set_xlim(0.62, 1.03)
    ax.set_ylim(2.0, 4.1)
    ax.set_xticks(np.arange(0.6, 1.01, 0.1))
    ax.set_yticks(np.arange(2.0, 4.01, 0.5))
    ax.set_xlabel("组间差异捕捉分数（越高越好）")
    ax.set_ylabel("5 折平均留出损失（越低越好）")
    ax.grid(True, color="#EEEEEE", lw=0.5)
    ax.set_axisbelow(True)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.55)
        ax.spines[side].set_color("#555555")

    fig.tight_layout()
    save(fig, "fig3_loss_score_map")


# --------------------------------------------------------------------------
# 4. feature capture
# --------------------------------------------------------------------------
def plot_feature_capture() -> None:
    summ = pd.read_csv(ANALYSIS / "MODEL_GROUP_CAPTURE_SUMMARY.csv").set_index("model").loc[MODELS]
    cap = pd.read_csv(ANALYSIS / "GROUP_DIFFERENCE_CAPTURE_BY_FEATURE.csv")
    feats = ["mean_CTX", "mean_abs_agl_velocity", "net_displacement", "mean_dist_to_midline"]
    feat_labels = ["CTX", "角速度绝对值", "净位移", "离中线距离"]
    mat = cap.pivot(index="feature", columns="model", values="capture_score").loc[feats, MODELS]

    # row 0 is the overall score; rows 1-4 are the individual features
    heat = np.vstack([summ["mean_capture_score"].to_numpy(), mat[MODELS].to_numpy()])
    row_labels = ["总体"] + feat_labels

    fig, ax = plt.subplots(figsize=(4.7, 3.20))
    im = ax.imshow(heat, cmap="Blues", vmin=0.5, vmax=1.0, aspect="auto")

    ax.set_xticks(np.arange(len(MODELS)))
    ax.set_xticklabels([])

    # coloured header strips above each model column, using the PPT fills
    ax.set_ylim(4.5, -0.95)
    for j, m in enumerate(MODELS):
        ax.add_patch(
            Rectangle((j - 0.5, -0.92), 1.0, 0.26,
                      facecolor=MODEL_COLOR[m], edgecolor=MODEL_DARK[m],
                      linewidth=0.45, zorder=3)
        )
        ax.text(j, -0.79, MODEL_LABEL[m], ha="center", va="center",
                fontsize=7.2, color="#222222", zorder=4)

    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8)
    ax.get_yticklabels()[0].set_fontweight("bold")

    # thin white cell borders
    ax.set_xticks(np.arange(-0.5, len(MODELS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.6)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", length=0)
    ax.axhline(0.5, color="white", lw=2.4)

    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            v = float(heat[i, j])
            r, g, b, _ = im.cmap(im.norm(v))
            luminance = 0.299 * r + 0.587 * g + 0.114 * b
            txt_color = "white" if luminance < 0.55 else "#222222"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=8.4, color=txt_color)

    for s in ax.spines.values():
        s.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.035)
    cbar.set_label("捕捉分数", fontsize=8)
    cbar.set_ticks(np.arange(0.5, 1.01, 0.1))
    cbar.ax.tick_params(labelsize=7, length=2, width=0.4)
    cbar.outline.set_linewidth(0.5)

    fig.tight_layout()
    save(fig, "fig3_feature_capture")


# --------------------------------------------------------------------------
# 5. CTX distribution violins
# --------------------------------------------------------------------------
def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    out = np.full_like(p, np.nan)
    order = np.argsort(p)
    m = len(p)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p[idx] * (m - rank))
        val = max(val, prev)
        out[idx] = val
        prev = val
    return out


def p_stars(p: float) -> str:
    if not np.isfinite(p):
        return "na"
    if p < 1e-4:
        return "****"
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def add_sig_bracket(ax, x1: float, x2: float, y: float, label: str) -> None:
    h = 0.012
    color = "#888888" if label == "ns" else "#333333"
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y],
            color=color, lw=0.55, clip_on=False, zorder=7)
    ax.text((x1 + x2) / 2, y + h + 0.008, label,
            ha="center", va="bottom", fontsize=5.8,
            color=color, zorder=8)


def plot_ctx_distribution(annotate_sig: bool = False,
                          name: str = "fig3_ctx_distribution") -> None:
    d = pd.read_csv(ANALYSIS / "PER_WORM_FEATURE_TABLE.csv")
    groups = [("Real Data", REAL_LABEL)] + [(m, MODEL_LABEL[m]) for m in MODELS]
    fig, axes = plt.subplots(1, 5, figsize=(6.3, 3.05), sharey=True)
    rng = np.random.default_rng(202606)
    alphas = [0.32, 0.48, 0.64]
    sig_pairs = [(0, 1), (0, 2), (1, 2)]
    sig_heights = [0.450, 0.500, 0.550]

    for ax, (m, title) in zip(axes, groups):
        col = REAL_COLOR if m == "Real Data" else MODEL_COLOR[m]
        edge_col = REAL_COLOR if m == "Real Data" else MODEL_LINE[m]
        title_col = "#333333" if m == "Real Data" else MODEL_TEXT[m]
        vals_by_cond = {}
        for k, c in enumerate(CONDS):
            vals = d[(d["condition"] == c) & (d["model"] == m)]["mean_CTX"].dropna().to_numpy()
            vals_by_cond[c] = vals
            pos = k + 1
            parts = ax.violinplot(
                [vals], positions=[pos], widths=0.72,
                showmeans=False, showmedians=False, showextrema=False,
                bw_method=0.35,
            )
            for body in parts["bodies"]:
                body.set_facecolor(to_rgba(col, alphas[k]))
                body.set_edgecolor(edge_col)
                body.set_linewidth(0.60)
                body.set_alpha(1.0)

            med = float(np.median(vals))
            ax.plot([pos - 0.14, pos + 0.14], [med, med],
                    color="#222222", lw=0.9, zorder=4)
            ax.scatter([pos], [float(np.mean(vals))], s=9,
                       facecolor="white", edgecolor="#222222",
                       linewidth=0.45, zorder=5)

            jit = rng.uniform(-0.16, 0.16, len(vals))
            ax.scatter(pos + jit, vals, s=1.4, color=edge_col, alpha=0.28,
                       linewidth=0, zorder=2)

        if annotate_sig:
            p_raw = []
            for i, j in sig_pairs:
                p_raw.append(mannwhitneyu(
                    vals_by_cond[CONDS[i]], vals_by_cond[CONDS[j]],
                    alternative="two-sided",
                ).pvalue)
            p_adj = holm_adjust(np.asarray(p_raw, dtype=float))
            for (i, j), y, p in zip(sig_pairs, sig_heights, p_adj):
                add_sig_bracket(ax, i + 1, j + 1, y, p_stars(float(p)))

        ax.axhline(0, color="#777777", lw=0.55, ls="--", zorder=1)
        ax.set_xlim(0.45, 3.55)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(["1 h", "4 h", "8 h"], fontsize=6.5)
        ax.set_title(title, fontsize=8.2, pad=4, color=title_col)
        ax.set_ylim(-0.23, 0.60)
        ax.set_yticks(np.arange(-0.2, 0.41, 0.1))
        ax.grid(axis="y", color="#EEEEEE", lw=0.4)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0, pad=1.5)
        ax.tick_params(axis="y", labelsize=6.5, length=2, width=0.4, pad=1.2)
        if ax is not axes[0]:
            ax.tick_params(labelleft=False)
        for side in ("left", "bottom"):
            ax.spines[side].set_linewidth(0.55)
            ax.spines[side].set_color("#555555")

    axes[0].set_ylabel("平均 CTX")
    fig.text(0.53, 0.020, "训练条件", ha="center", va="bottom", fontsize=8)
    fig.text(
        0.53, 0.975, "CTX > 0 表示趋向低盐，CTX < 0 表示趋向高盐",
        ha="center", va="top", fontsize=6.7, color="#555555",
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.94), w_pad=0.35)
    save(fig, name)


if __name__ == "__main__":
    plot_trajectory_comparison()
    plot_loss_comparison()
    plot_loss_score_map()
    plot_feature_capture()
    plot_ctx_distribution()
    plot_ctx_distribution(annotate_sig=True, name="fig3_ctx_distribution_sig")
    print("done")
