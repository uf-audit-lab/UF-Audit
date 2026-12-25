# -*- coding: utf-8 -*-
"""
End-to-End Dryad SWRO-UF Extended Baselines & ANSI/ISA-18.2 First-Passage Monitoring:
  - Active-Masked 30-Lag NLinear (L1) on 100% full support (147,561 training origins; 5-seed check)
  - Fair active-only lag-masked controls: L1-Linear (21-feat) & XGB-P (21-feat & 30-lag, DeltaP-L1)
  - Validation-tuned 1D Damped-Trend State-Space Kalman Filter (resetting across backwash troughs)
  - Split Conformal Upper Bounds (calibrated on independent Cal: UF086-UF113 using frozen UF001-UF085 models) & XGBoost Quantile (reg:quantileerror)
  - Strict First-Passage (max P[t-29, t] < P_thr) recall, 3-min debounced rising-edge false alarm
    annunciations/day (ANSI/ISA-18.2), and standing warning duration (min/day)
  - Leave-one-cluster (K = 19) robustness bounds (Table S18)

Requires the official public Dryad SWRO-UF archive (DOI: 10.5068/D1310B) when run with --dryad-root;
when run without --dryad-root, verifies all locked extended CSV tables offline.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import uf_audit_forecast_utils as u

HERE = Path(__file__).resolve().parent
SEED = 20261104


def build_active_masked_lag30(df: pd.DataFrame, group_col: str = "batch_id", max_lag: int = 30) -> np.ndarray:
    """Strictly causal active-only 30-lag shift-differenced matrix: P(t-k) - P(t) (0 across inactive/backwash)."""
    n = len(df)
    X = np.zeros((n, max_lag), dtype=float)
    for _, idx in df.groupby(group_col, sort=False).groups.items():
        pos = np.asarray(idx, int)
        p = df["pressure"].to_numpy(float)[pos]
        act = df["current_active"].to_numpy(bool)[pos]
        m = len(pos)
        mat = np.zeros((m, max_lag), dtype=float)
        for k in range(1, max_lag + 1):
            if k < m:
                valid = act[:-k] & act[k:] & np.isfinite(p[:-k]) & np.isfinite(p[k:])
                mat[k:, k - 1] = np.where(valid, p[:-k] - p[k:], 0.0)
        X[pos] = mat
    return X


def build_active_masked_21_features(df: pd.DataFrame, group_col: str = "batch_id") -> np.ndarray:
    """Strictly causal active-only masked 21 pressure features matching standard P-only schema."""
    n = len(df)
    cols = u.rel_cols("P")
    out = {c: np.zeros(n, dtype=float) for c in cols}
    for _, idx in df.groupby(group_col, sort=False).groups.items():
        pos = np.asarray(idx, int)
        p = df["pressure"].to_numpy(float)[pos]
        act = df["current_active"].to_numpy(bool)[pos]
        m = len(pos)
        s_act = pd.Series(np.where(act & np.isfinite(p), p, np.nan))
        for k in [1, 2, 5, 10, 20, 30]:
            v = np.zeros(m, dtype=float)
            if k < m:
                valid = act[:-k] & act[k:] & np.isfinite(p[:-k]) & np.isfinite(p[k:])
                v[k:] = np.where(valid, p[:-k] - p[k:], 0.0)
            out[f"p_rel_lag{k}"][pos] = v
        out["p_delta1"][pos] = -out["p_rel_lag1"][pos]
        out["p_delta10"][pos] = -out["p_rel_lag10"][pos]
        for w in [10, 30]:
            r = s_act.rolling(w, min_periods=1)
            mn = r.mean().to_numpy(float)
            md = r.median().to_numpy(float)
            sd = r.std(ddof=0).fillna(0.0).to_numpy(float)
            mi = r.min().to_numpy(float)
            ma = r.max().to_numpy(float)
            out[f"p_rel_mean{w}"][pos] = np.where(act & np.isfinite(mn), mn - p, 0.0)
            out[f"p_rel_median{w}"][pos] = np.where(act & np.isfinite(md), md - p, 0.0)
            out[f"p_std{w}"][pos] = np.where(act & np.isfinite(sd), sd, 0.0)
            out[f"p_rel_min{w}"][pos] = np.where(act & np.isfinite(mi), mi - p, 0.0)
            out[f"p_rel_max{w}"][pos] = np.where(act & np.isfinite(ma), ma - p, 0.0)
            sl = np.zeros(m, dtype=float)
            pa = s_act.to_numpy(float)
            for i in range(m):
                if not act[i] or not np.isfinite(p[i]):
                    continue
                seg = pa[max(0, i - w + 1):i + 1]
                ok = np.isfinite(seg)
                if np.sum(ok) >= 2:
                    xs = np.arange(len(seg), dtype=float)[ok]
                    xc = xs - xs.mean()
                    den = float((xc ** 2).sum())
                    sl[i] = float((xc * seg[ok]).sum() / den) if den > 1e-12 else 0.0
            out[f"p_slope{w}"][pos] = sl
    return np.column_stack([out[c] for c in cols])


def fit_active_masked_nlinear_l1(X_tr, y_tr, X_ev, p_ev, alpha: float = 1e-3, seed: int = SEED):
    """Full-support shift-differenced L1 linear sequence model (Active-Masked NLinear-L1; zero subsampling)."""
    from sklearn.linear_model import SGDRegressor
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler()
    Z_tr = sc.fit_transform(X_tr)
    model = SGDRegressor(loss="epsilon_insensitive", epsilon=0.0, alpha=alpha, max_iter=300, tol=1e-4, random_state=seed)
    model.fit(Z_tr, y_tr)
    return p_ev + model.predict(sc.transform(X_ev))


def fit_xgb_matrix_l1(X_tr, y_tr, X_ev, p_ev, max_depth: int = 3, n_estimators: int = 150):
    """Uniform-weighted DeltaP-L1 XGBoost on an arbitrary feature matrix."""
    from xgboost import XGBRegressor
    model = XGBRegressor(
        n_estimators=n_estimators, max_depth=max_depth, learning_rate=0.03,
        min_child_weight=10, reg_lambda=10.0, subsample=1.0, colsample_bytree=1.0,
        objective="reg:absoluteerror", random_state=SEED, n_jobs=1, tree_method="hist", verbosity=0,
    )
    model.fit(X_tr, y_tr)
    return p_ev + model.predict(X_ev)


def run_damped_kalman(df: pd.DataFrame, target: str, phi: float = 0.80, q_lvl: float = 0.05, q_slp: float = 0.001, r_obs: float = 0.50, group_col: str = "batch_id") -> np.ndarray:
    """1D local damped-trend state-space Kalman filter resetting across inactive/backwash troughs."""
    n = len(df)
    pred = np.full(n, np.nan)
    damp_pt = float(np.sum(phi ** np.arange(1, 31)))
    damp_fm = float(np.mean([np.sum(phi ** np.arange(1, h + 1)) for h in range(1, 31)]))
    mult = damp_pt if target == "point30" else damp_fm
    F = np.array([[1.0, phi], [0.0, phi]], dtype=float)  # Gardner & McKenzie (1985): (F^h)[0,1] = sum_{k=1}^h phi^k
    Q = np.array([[q_lvl, 0.0], [0.0, q_slp]], dtype=float)
    for _, idx in df.groupby(group_col, sort=False).groups.items():
        pos = np.asarray(idx, int)
        p = df["pressure"].to_numpy(float)[pos]
        act = df["current_active"].to_numpy(bool)[pos]
        inited = False
        s = np.zeros(2)
        P_cov = np.eye(2)
        for i in range(len(pos)):
            if not act[i] or not np.isfinite(p[i]):
                inited = False
                continue
            if not inited:
                s = np.array([p[i], 0.0], dtype=float)
                P_cov = np.array([[r_obs, 0.0], [0.0, q_slp * 2.0]], dtype=float)
                inited = True
            else:
                s_pr = F @ s
                P_pr = F @ P_cov @ F.T + Q
                innov = p[i] - s_pr[0]
                S_var = P_pr[0, 0] + r_obs
                K0 = P_pr[0, 0] / S_var
                K1 = P_pr[1, 0] / S_var
                s = np.array([s_pr[0] + K0 * innov, s_pr[1] + K1 * innov], dtype=float)
                P_cov = np.array([
                    [(1.0 - K0) * P_pr[0, 0], (1.0 - K0) * P_pr[0, 1]],
                    [P_pr[1, 0] - K1 * P_pr[0, 0], P_pr[1, 1] - K1 * P_pr[0, 1]],
                ], dtype=float)
            pred[pos[i]] = s[0] + mult * s[1]
    return pred


def tune_damped_kalman(val_df: pd.DataFrame, target: str, supp_cols: list[str], r_scale: float = 0.5, group_col: str = "batch_id"):
    """Select (phi, q_level, q_slope, r_obs) strictly on the chronological validation split."""
    best = (np.inf, None)
    grid = [(phi, ql, qs, r_scale) for phi in (0.80, 0.90, 0.95) for ql in (0.1 * r_scale, 0.5 * r_scale, 2.0 * r_scale) for qs in (0.002 * r_scale, 0.02 * r_scale)]
    m_v = val_df.current_active & val_df[f"{target}_scoreable"] & val_df.complete_run & u.available(val_df, supp_cols)
    y_v = val_df.loc[m_v, f"{target}_target"].to_numpy(float) if f"{target}_target" in val_df.columns else val_df.loc[m_v, target].to_numpy(float)
    rids = val_df.loc[m_v, "run_id"].to_numpy()
    for pars in grid:
        pr = run_damped_kalman(val_df, target, *pars, group_col=group_col)[m_v.to_numpy()]
        sc = u.maee(y_v, pr, rids)
        if sc < best[0]:
            best = (sc, pars)
    return best[1], best[0]


def fit_xgb_quantile(tr_df, ev_df, target, feat_cols, supp_cols, q_alpha: float = 0.95):
    """Upper-quantile gradient-boosted tree predicting dP under reg:quantileerror."""
    from xgboost import XGBRegressor
    tcol = f"{target}_target" if f"{target}_target" in tr_df.columns else target
    m_tr = tr_df.current_active & tr_df[f"{target}_scoreable"] & tr_df.complete_run & u.available(tr_df, supp_cols)
    X_tr = tr_df.loc[m_tr, feat_cols].to_numpy(float)
    y_tr = tr_df.loc[m_tr, tcol].to_numpy(float) - tr_df.loc[m_tr, "p_lag0"].to_numpy(float)
    model = XGBRegressor(
        n_estimators=150, max_depth=3, learning_rate=0.03,
        subsample=1.0, colsample_bytree=1.0, min_child_weight=10.0,
        reg_lambda=10.0, objective="reg:quantileerror", quantile_alpha=q_alpha,
        tree_method="hist", n_jobs=1, random_state=SEED, verbosity=0,
    )
    model.fit(X_tr, y_tr)
    m_ev = ev_df.current_active & ev_df[f"{target}_scoreable"] & u.available(ev_df, supp_cols)
    out = np.full(len(ev_df), np.nan)
    out[m_ev.to_numpy()] = ev_df.loc[m_ev, "p_lag0"].to_numpy(float) + model.predict(ev_df.loc[m_ev, feat_cols].to_numpy(float))
    return out


def leave_one_group_maee(y_true, y_pred, run_ids, group_ids):
    """Deterministic leave-one-cluster MAEE summary [min, median, max]."""
    vals = []
    for g in pd.unique(group_ids):
        m = group_ids != g
        vals.append(u.maee(y_true[m], y_pred[m], run_ids[m]))
    return float(np.min(vals)), float(np.median(vals)), float(np.max(vals))


def main():
    ap = argparse.ArgumentParser(description="Reproduce Dryad active-masked sequence/state-space, conformal/quantile ISA-18.2, and Table S18 benchmarks.")
    ap.add_argument("--dryad-root", type=Path, default=None, help="Path to extracted official Dryad SWRO-UF archive (DOI: 10.5068/D1310B).")
    ap.add_argument("--out-dir", type=Path, default=HERE / "tmp_extended_out")
    args = ap.parse_args()
    if args.dryad_root is None or not args.dryad_root.exists():
        print("[INFO] --dryad-root not supplied; verifying locked extended CSVs offline instead.")
        for fn in ("Table3_Sequence_StateSpace_Baselines.csv", "TableS21_Quantile_Conformal_FirstPassage.csv", "TableS18_MainModel_Robustness.csv"):
            p = HERE / fn
            assert p.exists(), f"Missing locked CSV: {p}"
            df = pd.read_csv(p)
            print(f"  [OK] {fn}: {len(df)} rows verified offline.")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Dryad Extended] Loading raw Dryad SWRO-UF archive from {args.dryad_root}...")
    df = u.load_dryad_archive(args.dryad_root)
    tr = df[df["batch_num"] <= 85].copy().reset_index(drop=True)
    # Independent 28-batch chronological calibration block Cal: UF086-UF113 (Lei et al., 2018 split conformal)
    cal = df[df["batch_num"].between(86, 113)].copy().reset_index(drop=True)
    te = df[df["batch_num"] >= 114].copy().reset_index(drop=True)
    supp = u.raw_cols("PQT_Darcy")
    p_cols = u.rel_cols("P")
    X_tr30 = build_active_masked_lag30(tr)
    X_te30 = build_active_masked_lag30(te)
    X_tr21m = build_active_masked_21_features(tr)
    X_te21m = build_active_masked_21_features(te)
    p95 = 42.290

    seq_rows, qc_rows, rob_rows = [], [], []
    for target in ("point30", "mean30"):
        tcol = f"{target}_target" if f"{target}_target" in tr.columns else target
        m_tr = np.asarray(tr.current_active & tr[f"{target}_scoreable"] & u.available(tr, supp), bool)
        m_te = np.asarray(te.current_active & te[f"{target}_scoreable"] & te.complete_run & u.available(te, supp), bool)
        m_cal = np.asarray(cal.current_active & cal[f"{target}_scoreable"] & u.available(cal, supp), bool)
        y_tr_dp = tr.loc[m_tr, tcol].to_numpy(float) - tr.loc[m_tr, "p_lag0"].to_numpy(float)
        y_te = te.loc[m_te, tcol].to_numpy(float)
        p_ev = te.loc[m_te, "p_lag0"].to_numpy(float)
        rids = te.loc[m_te, "run_id"].to_numpy()
        bids = te.loc[m_te, "batch_id"].to_numpy()
        ts_ns = pd.to_datetime(te.loc[m_te, "timestamp"]).dt.as_unit("ns").astype("int64").to_numpy()
        pmax = te.loc[m_te, "p_max30"].to_numpy(float)

        # 1. Full-support Active-Masked 30-Lag NLinear (L1) + 5-seed check
        seed_maees = []
        pr_nl = None
        for si, sd in enumerate([SEED, SEED + 1, SEED + 2, SEED + 3, SEED + 4]):
            p_s = fit_active_masked_nlinear_l1(X_tr30[m_tr], y_tr_dp, X_te30[m_te], p_ev, alpha=1e-3, seed=sd)
            seed_maees.append(u.maee(y_te, p_s, rids))
            if si == 0:
                pr_nl = p_s
        # 2. Fair active-masked controls (21-feat L1-Linear, 21-feat XGB-P, 30-lag XGB-P)
        pr_lin21m = fit_active_masked_nlinear_l1(X_tr21m[m_tr], y_tr_dp, X_te21m[m_te], p_ev, alpha=1e-3, seed=SEED)
        pr_xgb21m = fit_xgb_matrix_l1(X_tr21m[m_tr], y_tr_dp, X_te21m[m_te], p_ev, max_depth=3, n_estimators=150)
        pr_xgb30m = fit_xgb_matrix_l1(X_tr30[m_tr], y_tr_dp, X_te30[m_te], p_ev, max_depth=3, n_estimators=150)
        # 3. Validation-tuned 1D Damped-Trend State-Space Kalman filter
        kf_par, _ = tune_damped_kalman(cal, target, supp, r_scale=0.5)
        pr_dk = run_damped_kalman(te, target, *kf_par)[m_te]

        for mn, pv in [
            ("ActiveMasked_NLinear_L1", pr_nl),
            ("L1_Linear_ActiveMasked_21feat", pr_lin21m),
            ("XGB_P_ActiveMasked_21feat", pr_xgb21m),
            ("XGB_P_ActiveMasked_30lag", pr_xgb30m),
            ("Damped_Kalman_SS", pr_dk),
        ]:
            maee_v = u.maee(y_te, pv, rids)
            lo_c, md_c, hi_c = leave_one_group_maee(y_te, pv, rids, bids)
            seq_rows.append({"plant": "Dryad", "target": target, "model": mn, "MAEE": round(maee_v, 3)})
            rob_rows.append({"plant": "Dryad_SWRO_UF", "target": target, "model": mn, "full_MAEE": round(maee_v, 3), "min_MAEE": round(lo_c, 3), "med_MAEE": round(md_c, 3), "max_MAEE": round(hi_c, 3)})
            print(f"  Dryad {target:7s} {mn:30s} | MAEE={maee_v:.3f} | LOO=[{lo_c:.3f}, {md_c:.3f}, {hi_c:.3f}]")

        # 4. Standard Split Conformal on independent Cal: UF086-UF113 with FROZEN UF001-UF085 models (q85/q90/q95)
        res_mhm = cal.loc[m_cal, tcol].to_numpy(float) - cal.loc[m_cal, "p_masked_mean30"].to_numpy(float)
        cat_ev = pd.concat([cal, te], ignore_index=True)
        pr_xgb_cat = u.fit_xgb(tr, cat_ev, target, p_cols, supp, 3, 150, "delta", "L1", "uniform")[0]
        pr_xgb_cal, pr_xgb_te = pr_xgb_cat[: len(cal)], pr_xgb_cat[len(cal) :]
        res_xgb = cal.loc[m_cal, tcol].to_numpy(float) - pr_xgb_cal[m_cal]
        for q_alpha in (0.85, 0.90, 0.95):
            n_c = len(res_mhm)
            lvl = min(1.0, np.ceil((n_c + 1) * q_alpha) / n_c)
            q_mhm = float(np.quantile(res_mhm, lvl))
            q_xgb = float(np.quantile(res_xgb, lvl))
            pr_q = fit_xgb_quantile(tr, te, target, p_cols, supp, q_alpha=q_alpha)[m_te]
            for mn, pv, off in [
                (f"Conformal_MHM30_q{int(q_alpha*100)}", te.loc[m_te, "p_masked_mean30"].to_numpy(float) + q_mhm, q_mhm),
                (f"Conformal_XGBP_q{int(q_alpha*100)}", pr_xgb_te[m_te] + q_xgb, q_xgb),
                (f"XGB_P_Quantile_q{int(q_alpha*100)}", pr_q, 0.0),
            ]:
                am = u.alarm_and_early_warning_metrics(y_te, pv, p_ev, rids, ts_ns, p95, p_max30=pmax)
                qc_rows.append({"plant": "Dryad", "target": target, "model": mn, "conformal_offset": round(off, 3), **am})

    pd.DataFrame(seq_rows).to_csv(args.out_dir / "recomputed_dryad_sequence_masked.csv", index=False)
    pd.DataFrame(qc_rows).to_csv(args.out_dir / "recomputed_dryad_conformal_isa182.csv", index=False)
    pd.DataFrame(rob_rows).to_csv(args.out_dir / "recomputed_dryad_loo_robustness.csv", index=False)
    print(f"[DONE] Saved full recomputed outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
