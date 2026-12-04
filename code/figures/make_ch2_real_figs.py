# -*- coding: utf-8 -*-
"""Reproduce the real-data panels of thesis Figures 2.2-2.5.

These are the descriptive figures built directly from the tracking tables:
  fig2-2  real trajectories, 2 salt groups x 3 training durations
  fig2-3  per-worm mean CTX, 0-12 min
  fig2-4  mean distance to the plate midline over time
  fig2-5  one example trajectory with speed and angular velocity

The final thesis versions were laid out/annotated manually.  This script
regenerates the underlying panels from `condition_dict.pkl`; it does not
attempt to reproduce every label position or significance bracket.

Usage
-----
python code/figures/make_ch2_real_figs.py \
    --pkl data/condition_dict.pkl --out figures/generated
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

# Plate geometry used by SaveFeatures.py
WIDTH = 4100
HEIGHT = 3500
BIN = 10
PLATE_WIDTH_CM = 10.0
PIXEL_LENGTH_CM_PER_PX = PLATE_WIDTH_CM / WIDTH
MIDLINE_X = (WIDTH + 2 * BIN) / 2.0
FRAME_RATE = 20.0

LOW = {
    "3g-1gNa-1h": "1g-1h",
    "3g-1gNa-4h": "1g-4h",
    "1gNa-end(8x)": "1g-8h",
}
HIGH = {
    "3g-5gNa-1h": "5g-1h",
    "3g-5gNa-4h": "5g-4h",
    "5gNa-end(8x)": "5g-8h",
}
LOW_COLORS = ["#4C5BB5", "#7B3FA1", "#B04AA0"]
HIGH_COLORS = ["#D96A7A", "#E58A4E", "#E8B84A"]


def load_pkl(path: Path):
    import pickle

    with path.open("rb") as f:
        return pickle.load(f)


def xy(df: pd.DataFrame):
    xcol = "X" if "X" in df.columns else "x"
    ycol = "Y" if "Y" in df.columns else "y"
    return df[xcol].to_numpy(float), df[ycol].to_numpy(float)


def condition_frames(cd, key):
    return cd.get(key, [])


def style_axes(ax, xlim=(0, 4100), ylim=(0, 3100)):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks(np.arange(10, 4101, 1000))
    ax.set_yticks(np.arange(10, 3101, 1000))
    ax.tick_params(labelsize=8, length=2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.6)
        ax.spines[side].set_color("#777777")
    ax.grid(color="#EEEEEE", linewidth=0.5)
    ax.set_axisbelow(True)


def plot_trajectory_grid(cd, out: Path):
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 7.0), sharex=True, sharey=True)
    for row, (group, colors) in enumerate([(LOW, LOW_COLORS), (HIGH, HIGH_COLORS)]):
        for col, (key, label) in enumerate(group.items()):
            ax = axes[row, col]
            for df in condition_frames(cd, key):
                x, y = xy(df)
                if len(x) > 2:
                    ax.plot(x, y, color=colors[col], lw=0.35, alpha=0.35)
            style_axes(ax)
            ax.set_title(label, fontsize=10, color=colors[col], pad=4)
            if col == 0:
                ax.set_ylabel("垂直位置（像素）", fontsize=10)
            if row == 1:
                ax.set_xlabel("水平位置（像素）", fontsize=10)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig2-2_WormTraj_2x3_reproduced.pdf", bbox_inches="tight")
    fig.savefig(out / "fig2-2_WormTraj_2x3_reproduced.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_ctx(cd, out: Path):
    groups = list(LOW.items()) + list(HIGH.items())
    colors = LOW_COLORS + HIGH_COLORS
    data, labels = [], []
    for key, label in groups:
        vals = []
        for df in condition_frames(cd, key):
            if "Timestamp" in df.columns:
                df = df[df["Timestamp"] <= 12 * 60 * FRAME_RATE]
            for _, g in df.groupby("ID", sort=False):
                c = g["CTX"].dropna().to_numpy(float) if "CTX" in g else np.array([])
                if len(c) >= 50:
                    vals.append(float(np.mean(c)))
        data.append(np.asarray(vals))
        labels.append(label)

    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    parts = ax.violinplot(data, positions=np.arange(1, 7), widths=0.70,
                          showextrema=False, showmedians=False)
    for body, color in zip(parts["bodies"], colors):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.55)
        body.set_linewidth(0.6)
    ax.boxplot(data, positions=np.arange(1, 7), widths=0.12, patch_artist=True,
               showfliers=False,
               medianprops=dict(color="#222222", lw=1.0),
               boxprops=dict(facecolor="white", edgecolor="#555555", lw=0.5),
               whiskerprops=dict(color="#555555", lw=0.5),
               capprops=dict(color="#555555", lw=0.5))
    for i, vals in enumerate(data, start=1):
        if len(vals):
            ax.scatter(np.full(len(vals), i), vals, s=8, color="#222222",
                       alpha=0.55, linewidths=0, zorder=3)
    ax.axhline(0, color="#B86B5C", lw=0.8, ls="--")
    ax.set_xticks(np.arange(1, 7))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("平均 CTX", fontsize=11)
    ax.set_xlabel("实验条件", fontsize=11)
    ax.set_title("CTX 分布（0–12 分钟）", fontsize=12)
    ax.grid(axis="y", color="#EEEEEE", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig2-3_real_ctx_reproduced.pdf", bbox_inches="tight")
    fig.savefig(out / "fig2-3_real_ctx_reproduced.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_midline(cd, out: Path):
    groups = list(LOW.items()) + list(HIGH.items())
    colors = LOW_COLORS + HIGH_COLORS
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    time_min = np.arange(1, 30)
    for (key, label), color in zip(groups, colors):
        per_worm = []
        for df in condition_frames(cd, key):
            if "Timestamp" not in df.columns:
                continue
            x, _ = xy(df)
            ts = df["Timestamp"].to_numpy(float)
            minutes = np.floor(ts / (60 * FRAME_RATE)).astype(int)
            # positive = left of midline, matching the thesis figure
            dist_mm = (MIDLINE_X - x) * PIXEL_LENGTH_CM_PER_PX * 10.0
            row = []
            for m in time_min:
                v = dist_mm[minutes == m]
                row.append(float(np.nanmean(v)) if len(v) else np.nan)
            per_worm.append(row)
        arr = np.asarray(per_worm, float)
        if not len(arr):
            continue
        mean = np.nanmean(arr, axis=0)
        sem = np.nanstd(arr, axis=0, ddof=1) / np.sqrt(np.sum(np.isfinite(arr), axis=0))
        ax.errorbar(time_min, mean, yerr=sem, color=color, lw=1.2,
                    capsize=2, elinewidth=0.8, label=label)
    ax.axhline(0, color="#B86B5C", lw=0.8, ls="--")
    ax.set_xlabel("时间（分钟）", fontsize=11)
    ax.set_ylabel("距离（毫米）", fontsize=11)
    ax.set_title("平均离中线距离", fontsize=12)
    ax.set_xticks(np.arange(1, 30, 2))
    ax.grid(color="#EEEEEE", lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig2-4_MidDist_reproduced.pdf", bbox_inches="tight")
    fig.savefig(out / "fig2-4_MidDist_reproduced.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_example(cd, out: Path, condition="3g-1gNa-4h", worm_id=5,
                 start_frame=6000, end_frame=7500):
    frames = condition_frames(cd, condition)
    chosen = None
    for df in frames:
        sub = df[(df["ID"].astype(str) == str(worm_id)) &
                 (df["Timestamp"] >= start_frame) &
                 (df["Timestamp"] <= end_frame)]
        if len(sub) > 10:
            chosen = sub
            break
    if chosen is None:
        raise SystemExit(f"no data for {condition}, worm {worm_id}")

    x, y = xy(chosen)
    ts = chosen["Timestamp"].to_numpy(float)
    speed = chosen["speed"].to_numpy(float) if "speed" in chosen else np.full(len(x), np.nan)
    agl = chosen["agl_velocity"].to_numpy(float) if "agl_velocity" in chosen else np.full(len(x), np.nan)

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6),
                             gridspec_kw={"width_ratios": [1.0, 1.9, 1.5]})
    ax = axes[0]
    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segs = np.concatenate([points[:-1], points[1:]], axis=1)
    lc = LineCollection(segs, cmap="Spectral_r", linewidth=1.3)
    lc.set_array(ts[:-1])
    ax.add_collection(lc)
    ax.autoscale()
    ax.set_xlabel("水平位置", fontsize=9)
    ax.set_ylabel("垂直位置", fontsize=9)
    ax.set_title("示例轨迹", fontsize=10)
    ax.grid(color="#EEEEEE", lw=0.5)

    axes[1].plot(ts, speed, color="#E56B6F", lw=0.9, label="平滑线速度")
    axes[1].axhline(np.nanmean(speed), color="#B86B5C", lw=0.8, ls="--")
    axes[1].set_xlabel("时间帧", fontsize=9)
    axes[1].set_ylabel("线速度", fontsize=9)
    axes[1].set_title("线速度", fontsize=10)
    axes[1].legend(frameon=False, fontsize=7)

    axes[2].plot(ts, agl, color="#4C78A8", lw=0.9, label="平滑角速度")
    axes[2].axhline(np.nanmean(agl), color="#4C78A8", lw=0.8, ls="--")
    axes[2].set_xlabel("时间帧", fontsize=9)
    axes[2].set_ylabel("角速度", fontsize=9)
    axes[2].set_title("角速度", fontsize=10)
    axes[2].legend(frameon=False, fontsize=7)

    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig2-5_trajectory_speed_reproduced.pdf", bbox_inches="tight")
    fig.savefig(out / "fig2-5_trajectory_speed_reproduced.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", type=Path, default=Path("data/condition_dict.pkl"))
    ap.add_argument("--out", type=Path, default=Path("figures/generated"))
    ap.add_argument("--example-condition", default="3g-1gNa-4h")
    ap.add_argument("--example-worm", default="5")
    ap.add_argument("--start-frame", type=int, default=6000)
    ap.add_argument("--end-frame", type=int, default=7500)
    args = ap.parse_args()
    cd = load_pkl(args.pkl)
    plot_trajectory_grid(cd, args.out)
    plot_ctx(cd, args.out)
    plot_midline(cd, args.out)
    plot_example(cd, args.out, args.example_condition, args.example_worm,
                 args.start_frame, args.end_frame)
    print("saved Chapter 2 reproductions to", args.out)


if __name__ == "__main__":
    main()
