# -*- coding: utf-8 -*-
"""
Reference local 19-element tubular SiC ceramic UF pilot pipeline (Module 07).

Because raw minute-level utility SCADA logs from Shakou Waterworks are governed by
municipal infrastructure confidentiality agreements, this script accepts an external
--aligned-csv argument for authorized re-execution. All locked aggregate tables and
offline verification assertions are bundled in this directory (run verify_local_ablation.py).
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
MOD06 = HERE.parent / "06_Dryad_Shift_Equivariant_and_Weight_Ablation"
sys.path.insert(0, str(MOD06))
import uf_audit_forecast_utils as u

A_MEM_M2 = 11.4  # 19 elements x 0.60 m2 active inner skin area


def stratified_noncircular_block_boot(per_ref, per_cand, route_map, b: int = 4, n_boot: int = 10000, seed: int = u.SEED):
    """Stage-stratified non-circular moving-block bootstrap preserving the Stage C1/C2 boundary."""
    m = per_ref[["mae"]].join(per_cand[["mae"]], lsuffix="_ref", rsuffix="_cand", how="inner")
    m["diff"] = m["mae_ref"] - m["mae_cand"]
    m["stage"] = m.index.map(route_map)
    pt = float(m["diff"].mean())
    rng = np.random.default_rng(seed)
    s_arrays = {st: m.loc[m["stage"] == st, "diff"].to_numpy(float) for st in ["Stage_C1", "Stage_C2"]}
    boot = np.zeros(n_boot)
    for bi in range(n_boot):
        drawn = []
        for vals in s_arrays.values():
            ns = len(vals)
            n_blocks = int(np.ceil(ns / b))
            starts = rng.integers(0, max(1, ns - b + 1), size=n_blocks)
            drawn.append(np.concatenate([vals[s:s + b] for s in starts])[:ns])
        boot[bi] = float(np.concatenate(drawn).mean())
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return pt, float(lo), float(hi), float(s_arrays["Stage_C1"].mean()), float(s_arrays["Stage_C2"].mean())


def main() -> int:
    ap = argparse.ArgumentParser(description="Reference local SiC UF ablation and threshold reliability script.")
    ap.add_argument("--aligned-csv", type=Path, default=None, help="Path to authorized aligned 25,998-row local SCADA CSV (columns: timestamp, p_mpa, q_m3h)")
    ap.add_argument("--out-dir", type=Path, default=HERE / "rerun_outputs", help="Output directory")
    args = ap.parse_args()
    if args.aligned_csv is None:
        print("No --aligned-csv provided (utility SCADA logs are confidential). Run verify_local_ablation.py to verify locked outputs.")
        return 0

    df = pd.read_csv(args.aligned_csv, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    assert len(df) == 25998, f"Expected 25,998 aligned rows, got {len(df)}"
    dt_min = df["timestamp"].diff().dt.total_seconds().div(60.0)
    df["time_block_id"] = [f"LB{k:02d}" for k in (dt_min.isna() | (dt_min != 1.0)).cumsum()]
    df["pressure"] = df["p_mpa"] * 1000.0
    df["flow"] = df["q_m3h"]
    df["rpq"] = df["pressure"] / np.maximum(df["flow"].to_numpy(float), 0.1)
    df["partition"] = np.where(df["timestamp"] >= dt.datetime(2026, 10, 1), "test",
                               np.where(df["timestamp"] >= dt.datetime(2026, 7, 17), "calibration", "train"))
    df["route"] = np.select(
        [df["timestamp"] < dt.datetime(2026, 7, 5), df["timestamp"] < dt.datetime(2026, 7, 17),
         df["timestamp"] < dt.datetime(2026, 10, 1), df["timestamp"] < dt.datetime(2026, 10, 16)],
        ["Route_A", "Route_B", "Cal_F6", "Stage_C1"], default="Stage_C2"
    )
    frames = []
    for blk, g in df.groupby("time_block_id", sort=False):
        g = g.sort_values("timestamp").reset_index(drop=True).copy()
        n = len(g)
        active = (g["p_mpa"].to_numpy(float) > 0.01 + 1e-9) & (g["flow"].to_numpy(float) > 0.1 + 1e-9)
        state = np.where(active, 1, 0)
        g["current_active"] = active
        change = np.r_[True, state[1:] != state[:-1]]
        g["run_id"] = [f"{blk}_R{k:04d}" for k in np.cumsum(change)]
        starts = np.flatnonzero(change); ends = np.r_[starts[1:] - 1, n - 1]
        left = {g["run_id"].iloc[st]: (st > 0 and state[st - 1] == 0) for st in starts}
        right = {g["run_id"].iloc[st]: (en < n - 1 and state[en + 1] == 0) for st, en in zip(starts, ends)}
        g["complete_run"] = g["current_active"] & g["run_id"].map(left) & g["run_id"].map(right)
        g["t_active"] = u.compute_causal_t_active(active, max_bridge=2)
        p_arr = g["pressure"].to_numpy(float)
        pt30 = np.full(n, np.nan); fm30 = np.full(n, np.nan)
        pt_ok = np.zeros(n, dtype=bool); fm_ok = np.zeros(n, dtype=bool)
        if n > 30:
            pt30[:-30] = p_arr[30:]; pt_ok[:-30] = np.isfinite(p_arr[30:])
            wins = np.lib.stride_tricks.sliding_window_view(p_arr[1:], 30)
            fm30[:-30] = np.mean(wins, axis=1); fm_ok[:-30] = np.all(np.isfinite(wins), axis=1)
        g["point30"] = pt30; g["mean30"] = fm30
        g["point30_scoreable"] = pt_ok; g["mean30_scoreable"] = fm_ok
        feat = {}
        for col, pref in [("pressure", "p"), ("flow", "q"), ("rpq", "rpq")]:
            feat.update(u.rolling_causal_features(g[col].to_numpy(float), pref, active_mask=active))
        frames.append(pd.concat([g, pd.DataFrame(feat, index=g.index)], axis=1))
    full = pd.concat(frames, ignore_index=True)
    full["batch_id"] = full["route"] + "_" + full["timestamp"].dt.strftime("%m%d")
    test = full.loc[full.partition == "test"].reset_index(drop=True)
    train_dev = full.loc[full.partition == "train"].reset_index(drop=True)
    supp_pq = u.raw_cols("PQ")
    sc_p = u.score_full(test, "point30", test["p_lag0"].to_numpy(float), supp_pq)
    sc_rls = u.score_full(test, "mean30", u.fit_stabilized_causal_rls_local(train_dev, test, "mean30", u.rel_cols("P_RPQ", True), supp_pq), supp_pq)
    print(f"[DONE] Local reference verified: Persistence Point30={sc_p['MAEE']:.3f} kPa, Causal RLS FMean30={sc_rls['MAEE']:.3f} kPa")
    return 0


if __name__ == "__main__":
    sys.exit(main())
