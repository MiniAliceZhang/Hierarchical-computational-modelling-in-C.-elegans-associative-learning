# -*- coding: utf-8 -*-
"""Compute PR-like statistics for the KRW non-switch model.

The non-switch model has no explicit WV/PR state.  To compare it with the
switch and AR(1) models on the same footing, simulate its kinematics and run
the same two-state HMM inference used for the real and switch data.

This script reproduces the `KRW non-switch` row of thesis Table 3.5 when the
lab caches (`hmm_seq_cache`) and fit parameters are available.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"E:\ZHY\code\AssociativeModel")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import DistributionOverlapDecision as dod
import hmm_pr_analysis as hmm
from kinematic_utils import speed_profile_from_cache

CONDS = ["3g-1gNa-1h", "3g-1gNa-4h", "1gNa-end(8x)"]
FNAME = {"3g-1gNa-1h": "3g-1gNa-1h", "3g-1gNa-4h": "3g-1gNa-4h", "1gNa-end(8x)": "1gNa-end8x"}
N_SIM = 50
STRIDE = 5
MAX_LAG = 10


def state_acf(s, max_lag=MAX_LAG):
    s = np.asarray(s, float)
    p = float(np.mean(s))
    den = p * (1.0 - p)
    if den <= 0:
        return np.full(max_lag + 1, np.nan)
    out = [1.0]
    for k in range(1, max_lag + 1):
        out.append(float(np.mean((s[:-k] - p) * (s[k:] - p)) / den))
    return np.array(out)


def main():
    params = pd.read_csv(ROOT / "Fitting" / "SingleConc_resultsV13_CV_features" / "ALL_CONDITIONS_results.csv")
    rows = []
    for cond in CONDS:
        with (ROOT / "Fitting" / "hmm_seq_cache" / (FNAME[cond] + ".pkl")).open("rb") as f:
            seq = pickle.load(f)
        profile = speed_profile_from_cache(seq)
        p = params[(params.condition == cond) & (params.model == "KRW")].iloc[0].to_dict()
        sim = dod.simulate_population(p, "KRW", N_SIM, dod.MAX_TIMESTAMP, dod.DT_REAL,
                                      profile, None, n_jobs=1, seed_base=20261116,
                                      return_xy=True)
        agl = [g["abs_agl_velocity"].to_numpy()[::STRIDE] for _, g in sim.groupby("ID")]
        obs, _ = hmm.make_obs(agl, 90)
        pi, A = hmm.fit_hmm(obs)
        states = [hmm.viterbi(y, pi, A, hmm.P0, hmm.P1) for y in obs]
        d = pd.DataFrame([hmm.run_stats(s == 1) for s in states])
        d["state_acf1"] = [state_acf(s)[1] for s in states]
        rows.append({
            "condition": cond,
            "model": "KRW non-switch",
            "n": len(d),
            "pr_fraction": d["fraction"].mean(),
            "pr_fraction_sem": d["fraction"].std(ddof=1) / np.sqrt(len(d)),
            "events_per_min": d["events_per_min"].mean(),
            "duration_s": d["duration_s"].mean(),
            "state_acf1": d["state_acf1"].mean(),
            "state_acf1_sem": d["state_acf1"].std(ddof=1) / np.sqrt(len(d)),
        })
        del sim

    out = pd.DataFrame(rows)
    out_path = ROOT / "Fitting" / "nonswitch_validation_summary.csv"
    out.to_csv(out_path, index=False)
    print(out.round(3).to_string(index=False))
    print("saved", out_path)


if __name__ == "__main__":
    main()
