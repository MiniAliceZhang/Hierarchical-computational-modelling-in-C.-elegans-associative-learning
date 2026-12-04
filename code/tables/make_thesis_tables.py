# -*- coding: utf-8 -*-
"""Generate the data tables used in the thesis from the released result CSVs.

Tables that are conceptual (literature/experimental-design summaries) are
documented in `tables/MANUAL_TABLES.md`; they have no numerical source CSV.

Outputs
-------
tables/generated/
  table2_1_conditions.csv
  table2_2_samples.csv
  table2_3_simulation_steps.csv
  table2_4_parameter_ranges.csv
  table2_5_metrics.csv
  table3_1_spatial.csv
  table3_2_final_params.csv
  table3_3_boundary.csv
  table3_4_pr_ablation.csv
  table3_5_model_direct.csv
  table3_6_high_salt.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
V13 = ROOT / "results" / "v13"
VAL = ROOT / "results" / "validation"
OUT = ROOT / "tables" / "generated"
OUT.mkdir(parents=True, exist_ok=True)

CONDS = ["3g-1gNa-1h", "3g-1gNa-4h", "1gNa-end(8x)"]
COND_LABEL = {"3g-1gNa-1h": "1 h", "3g-1gNa-4h": "4 h", "1gNa-end(8x)": "8 h"}
MODELS = ["RW", "RW_switch", "KRW", "KRW_switch"]
MODEL_LABEL = {"RW": "RW", "RW_switch": "RW-switch", "KRW": "KRW", "KRW_switch": "KRW-switch"}


def write(df: pd.DataFrame, name: str):
    path = OUT / name
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print("wrote", path.relative_to(ROOT))


def table2_1_conditions():
    rows = [
        {"condition": "1 h", "training": "1 g/L NaCl + food, 60 min", "test": "90 min recording; first 12 min fitted", "main": "yes"},
        {"condition": "4 h", "training": "1 g/L NaCl + food, 240 min", "test": "90 min recording; first 12 min fitted", "main": "yes"},
        {"condition": "8 h", "training": "1 g/L and 5 g/L alternating, 8 blocks x 60 min", "test": "90 min recording; first 12 min fitted", "main": "yes"},
        {"condition": "high salt", "training": "5 g/L NaCl, 1/4/8 h", "test": "90 min recording; first 12 min fitted", "main": "descriptive only (Table 3.6)"},
    ]
    write(pd.DataFrame(rows), "table2_1_conditions.csv")


def table2_2_samples():
    d = pd.read_csv(V13 / "PER_WORM_FEATURE_TABLE.csv")
    d = d[d["model"] == "Real Data"].copy()
    rows = []
    for cond in CONDS:
        g = d[d["condition"] == cond]
        rows.append({
            "condition": COND_LABEL[cond],
            "n": int(g["ID"].nunique()),
            "mean_CTX": g["mean_CTX"].mean(),
            "SD_CTX": g["mean_CTX"].std(ddof=1),
            "mean_abs_agl_velocity": g["mean_abs_agl_velocity"].mean(),
            "mean_net_displacement": g["net_displacement"].mean(),
            "mean_dist_to_midline": g["mean_dist_to_midline"].mean(),
        })
    write(pd.DataFrame(rows), "table2_2_samples.csv")


def table2_3_simulation_steps():
    rows = [
        {"step": "initialise", "operation": "set start, heading, state WV; choose target by p_high; record selected value"},
        {"step": "per frame", "operation": "compute local salt concentration, gradient and speed; re-select target every 30 frames"},
        {"step": "WV update", "operation": "heading += sign * k_WV * R degrees + N(0, sigma_WV)"},
        {"step": "PR decision", "operation": "sample PR entry by logit; if entering, sample turn N(180, sigma_PR) and duration"},
        {"step": "boundary/pause", "operation": "reflect at boundary with 30 deg noise; 0.005 pause probability for 10-30 frames"},
        {"step": "record", "operation": "save x, y, speed, heading, state; 80 trajectories x 3 seeds per condition"},
    ]
    write(pd.DataFrame(rows), "table2_3_simulation_steps.csv")


def table2_4_parameter_ranges():
    rows = [
        ("w1", "low-salt mean value; fixed to 0 when absent", "all", "0.5--5"),
        ("w2", "high-salt mean value; fixed to 0 when absent", "all", "0.5--5"),
        ("c1", "uncertainty of low-salt value", "KRW / KRW-switch", "1e-6--5"),
        ("c2", "uncertainty of high-salt value; 0 when absent", "KRW / KRW-switch", "1e-6--5"),
        ("a0", "baseline PR logit", "switch", "-6-- -1"),
        ("a_dr", "deviation term in PR logit", "switch", "0.1--50"),
        ("a_reward", "reward main effect in PR logit", "switch", "-3--3"),
        ("a_interaction", "reward x deviation interaction", "switch", "-10--10"),
        ("k_WV", "WV turn gain (deg/frame/reward)", "switch", "0.1--20"),
        ("sigma_WV", "WV turn noise (deg)", "switch", "1--15"),
        ("sigma_PR", "PR turn-angle noise (deg)", "switch", "15--45"),
        ("amp_scale", "non-switch turn-amplitude scale", "non-switch", "1--100"),
    ]
    write(pd.DataFrame(rows, columns=["parameter", "meaning", "model", "range"]),
          "table2_4_parameter_ranges.csv")


def table2_5_metrics():
    rows = [
        ("held-out loss", "mean held-out loss over 5 test folds", ">=0", "prediction within a condition"),
        ("capture score", "weighted agreement of group-difference structure", "0--1", "descriptive group structure"),
        ("Cliff's delta", "ordinal effect size between conditions", "-1--1", "effect magnitude"),
        ("Holm p", "family-wise corrected pairwise p", "0--1", "significance of pairwise contrasts"),
        ("train-test gap", "training loss minus held-out loss", "can be negative", "overfitting check"),
    ]
    write(pd.DataFrame(rows, columns=["metric", "definition", "range", "what_it_answers"]),
          "table2_5_metrics.csv")


def table3_1_spatial():
    d = pd.read_csv(V13 / "PER_WORM_FEATURE_TABLE.csv")
    g = (d.groupby(["condition", "model"])["mean_dist_to_midline"]
         .mean().reset_index())
    g["condition"] = g["condition"].map(COND_LABEL)
    g["model"] = g["model"].replace({"Real Data": "Real Data", **MODEL_LABEL})
    wide = g.pivot(index="condition", columns="model", values="mean_dist_to_midline")
    wide = wide.reindex([COND_LABEL[c] for c in CONDS])
    wide = wide[["Real Data"] + [MODEL_LABEL[m] for m in MODELS]]
    wide.to_csv(OUT / "table3_1_spatial.csv", encoding="utf-8-sig")
    print("wrote", (OUT / "table3_1_spatial.csv").relative_to(ROOT))


def table3_2_final_params():
    d = pd.read_csv(V13 / "ALL_CONDITIONS_results.csv")
    d = d[d["model"].isin(["RW_switch", "KRW_switch"])].copy()
    d["condition"] = d["condition"].map(COND_LABEL)
    d["model"] = d["model"].map(MODEL_LABEL)
    cols = ["condition", "model", "w1", "w2", "c1", "c2", "a0", "a_dr", "a_reward", "a_interaction"]
    write(d[cols], "table3_2_final_params.csv")


def table3_3_boundary():
    """Rows printed in thesis Table 3.3.

    These are the boundary hits that change the interpretation in the thesis.
    Structural zeros (e.g. c2=0 when the high-salt cue is absent) are not
    counted as fitted-boundary hits.
    """
    d = pd.read_csv(V13 / "ALL_CONDITIONS_results.csv")
    selected = [
        ("3g-1gNa-4h", "RW_switch", "w1", "lower", 0.5),
        ("3g-1gNa-4h", "KRW_switch", "c1", "upper", 5.0),
        ("1gNa-end(8x)", "KRW_switch", "c1", "lower", 1e-6),
        ("1gNa-end(8x)", "KRW_switch", "a0", "lower", -6.0),
        ("1gNa-end(8x)", "KRW_switch", "a_dr", "lower", 0.1),
    ]
    rows = []
    for cond, model, param, side, bound in selected:
        r = d[(d["condition"] == cond) & (d["model"] == model)].iloc[0]
        rows.append({
            "condition": COND_LABEL[cond], "model": MODEL_LABEL[model],
            "parameter": param, "value": r[param], "side": side,
            "bound": bound,
        })
    write(pd.DataFrame(rows), "table3_3_boundary.csv")


def table3_4_pr_ablation():
    h = pd.read_csv(VAL / "hmm_pr_summary.csv")
    v = pd.read_csv(VAL / "value_state_summary.csv")
    rows = []
    for cond in CONDS:
        hr = h[h["condition"] == cond].iloc[0]
        rec = {"condition": COND_LABEL[cond], "real_HMM": hr["hmm_pr_fraction"]}
        for m, col in [
            ("KRW full", "KRW_switch_full"), ("KRW no interaction", "KRW_switch_no_interaction"),
            ("KRW no value", "KRW_switch_no_value"), ("RW full", "RW_switch_full"),
            ("RW no value", "RW_switch_no_value"),
        ]:
            sub = v[(v["condition"] == cond) & (v["model"] == col)]
            rec[m] = sub["state_pr_fraction"].iloc[0] if len(sub) else np.nan
        rows.append(rec)
    write(pd.DataFrame(rows), "table3_4_pr_ablation.csv")


def table3_5_model_direct():
    d = pd.read_csv(VAL / "temporal_validation_summary.csv")
    extra = VAL / "nonswitch_validation_summary.csv"
    if extra.exists():
        n = pd.read_csv(extra)
        d = pd.concat([d, n], ignore_index=True)
    d["condition"] = d["condition"].map(COND_LABEL)
    order = {"Real HMM": 0, "KRW-switch": 1, "KRW non-switch": 2, "KRW-AR1": 3}
    d["_order"] = d["model"].map(order)
    d = d.sort_values(["condition", "_order"])
    cols = ["condition", "model", "n", "pr_fraction", "duration_s", "state_acf1"]
    write(d[cols], "table3_5_model_direct.csv")


def table3_6_high_salt():
    d = pd.read_csv(VAL / "high_salt_ctx_summary.csv")
    d = d[d["group"] == "high"].copy()
    d["condition"] = d["condition"].replace({
        "3g-5gNa-1h": "1 h", "3g-5gNa-4h": "4 h", "5gNa-end(8x)": "8 h"
    })
    cols = ["condition", "n", "mean_CTX", "ci_low", "ci_high", "positive_fraction", "wilcoxon_p"]
    write(d[cols], "table3_6_high_salt.csv")


def main():
    table2_1_conditions()
    table2_2_samples()
    table2_3_simulation_steps()
    table2_4_parameter_ranges()
    table2_5_metrics()
    table3_1_spatial()
    table3_2_final_params()
    table3_3_boundary()
    table3_4_pr_ablation()
    table3_5_model_direct()
    table3_6_high_salt()


if __name__ == "__main__":
    main()
