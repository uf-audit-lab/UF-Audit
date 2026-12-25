# -*- coding: utf-8 -*-
"""
Self-contained causal feature engineering, forecasting, bootstrap inference,
and threshold-monitoring utilities for short-term ultrafiltration pressure benchmarks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 20261104
VAL_FOLDS = [[21, 33], [34, 46], [47, 59], [60, 72], [73, 85]]
XGB_GRID = [(2, 150), (2, 400), (3, 150), (3, 400)]
PSIG_TO_KPA = 6.894757293168361


def otsu(values, bins: int = 256) -> float:
    """256-bin Otsu thresholding on finite observations."""
    a = np.asarray(values, float)
    a = a[np.isfinite(a)]
    hist, edges = np.histogram(a, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2.0
    p = hist / hist.sum()
    w = np.cumsum(p)
    m = np.cumsum(p * centers)
    ov = m[-1]
    valid = (w > 0) & (w < 1)
    obj = np.full(len(w), -np.inf)
    obj[valid] = (ov * w[valid] - m[valid]) ** 2 / (w[valid] * (1.0 - w[valid]))
    return float(edges[int(np.argmax(obj)) + 1])


def water_viscosity_pas(temp_c):
    """Vogel dynamic viscosity relation for water in Pa s (T in deg C)."""
    return 2.414e-5 * np.power(10.0, 247.8 / (temp_c + 133.15))


def rolling_causal_features(arr, prefix: str, active_mask=None) -> dict:
    """Exact 21 causal features on a 1-min contiguous grid plus optional active-only masked trailing means."""
    n = len(arr)
    out = {}
    for k in [0, 1, 2, 5, 10, 20, 30]:
        v = np.full(n, np.nan, dtype=float)
        if k == 0:
            v[:] = arr
        elif k < n:
            v[k:] = arr[:-k]
        out[f"{prefix}_lag{k}"] = v
    s = pd.Series(arr)
    for w in [10, 30]:
        r = s.rolling(w, min_periods=w)
        out[f"{prefix}_mean{w}"] = r.mean().to_numpy(float)
        out[f"{prefix}_median{w}"] = r.median().to_numpy(float)
        out[f"{prefix}_std{w}"] = r.std(ddof=0).to_numpy(float)
        out[f"{prefix}_min{w}"] = r.min().to_numpy(float)
        out[f"{prefix}_max{w}"] = r.max().to_numpy(float)
        x = np.arange(w, dtype=float)
        xc = x - x.mean()
        denom = float((xc ** 2).sum())
        vals = np.full(n, np.nan, dtype=float)
        if n >= w:
            wins = np.lib.stride_tricks.sliding_window_view(arr, w)
            ok = np.all(np.isfinite(wins), axis=1)
            sl = np.full(len(wins), np.nan, dtype=float)
            if np.any(ok):
                sl[ok] = (wins[ok] @ xc) / denom
            vals[w - 1:] = sl
        out[f"{prefix}_slope{w}"] = vals
    out[f"{prefix}_delta1"] = out[f"{prefix}_lag0"] - out[f"{prefix}_lag1"]
    out[f"{prefix}_delta10"] = out[f"{prefix}_lag0"] - out[f"{prefix}_lag10"]
    l0 = out[f"{prefix}_lag0"]
    for k in [1, 2, 5, 10, 20, 30]:
        out[f"{prefix}_rel_lag{k}"] = out[f"{prefix}_lag{k}"] - l0
    for w in [10, 30]:
        for stat in ["mean", "median", "min", "max"]:
            out[f"{prefix}_rel_{stat}{w}"] = out[f"{prefix}_{stat}{w}"] - l0
    if active_mask is not None and prefix == "p":
        s_act = pd.Series(np.where(active_mask, arr, np.nan))
        for w in [10, 30]:
            out[f"p_masked_mean{w}"] = s_act.rolling(w, min_periods=1).mean().to_numpy(float)
    return out


def compute_causal_t_active(active_arr: np.ndarray, max_bridge: int = 2) -> np.ndarray:
    """Causal elapsed active-filtration duration (min), bridging brief <=max_bridge min dips."""
    n = len(active_arr)
    t_act = np.zeros(n, dtype=float)
    cur = 0
    gap = 0
    for i in range(n):
        if active_arr[i]:
            if cur > 0 and 0 < gap <= max_bridge:
                cur += gap + 1
            elif cur > 0 and gap == 0:
                cur += 1
            else:
                cur = 1
            gap = 0
            t_act[i] = float(cur)
        else:
            gap += 1
            if gap > max_bridge:
                cur = 0
            t_act[i] = 0.0
    return t_act


def raw_cols(fs: str, lag_only: bool = False) -> list[str]:
    pre_map = {
        "P": ["p"], "PQ": ["p", "q"], "PQT": ["p", "q", "temp"],
        "P_RPQ": ["p", "rpq"], "P_Darcy": ["p", "rdarcy"], "PQT_Darcy": ["p", "q", "temp", "rdarcy"],
        "P_Darcy_old": ["p", "rdarcy_old"], "PQT_Darcy_old": ["p", "q", "temp", "rdarcy_old"],
    }
    pre = pre_map[fs]
    suf = [f"lag{k}" for k in [0, 1, 2, 5, 10, 20, 30]]
    if not lag_only:
        suf += [f"{s}{w}" for w in [10, 30] for s in ["mean", "median", "std", "min", "max", "slope"]]
        suf += ["delta1", "delta10"]
    return [f"{p}_{s}" for p in pre for s in suf]


def rel_cols(fs: str, all_channels_rel: bool = False, lag_only: bool = False, include_t_active: bool = False) -> list[str]:
    pre_map = {
        "P": ["p"], "PQ": ["p", "q"], "PQT": ["p", "q", "temp"],
        "P_RPQ": ["p", "rpq"], "P_Darcy": ["p", "rdarcy"], "PQT_Darcy": ["p", "q", "temp", "rdarcy"],
        "P_Darcy_old": ["p", "rdarcy_old"], "PQT_Darcy_old": ["p", "q", "temp", "rdarcy_old"],
    }
    pre = pre_map[fs]
    rel_set = set(pre) if all_channels_rel else {"p"}
    out = []
    for p in pre:
        if p in rel_set:
            suf = [f"rel_lag{k}" for k in [1, 2, 5, 10, 20, 30]]
            if not lag_only:
                for w in [10, 30]:
                    for s in ["mean", "median", "min", "max"]:
                        suf.append(f"rel_{s}{w}")
                    for s in ["std", "slope"]:
                        suf.append(f"{s}{w}")
                suf += ["delta1", "delta10"]
            out += [f"{p}_{s}" for s in suf]
        else:
            out += raw_cols({"p": "P", "q": "PQ", "temp": "PQT"}[p], lag_only=lag_only)
    if include_t_active:
        out.append("t_active")
    return out


def available(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return np.all(np.isfinite(df[cols].to_numpy(float)), axis=1)


def make_weights(df_sub: pd.DataFrame, mode: str) -> np.ndarray:
    if mode == "uniform":
        return np.ones(len(df_sub), dtype=float)
    counts = df_sub.groupby("run_id")["run_id"].transform("count").to_numpy(float)
    w = 1.0 / counts if mode == "inv_nr" else 1.0 / np.maximum(counts, 30.0)
    return w * (len(w) / w.sum())


def score_full(df_eval: pd.DataFrame, target: str, pred: np.ndarray, support_cols: list[str]) -> dict:
    mask_all = df_eval.current_active & df_eval[target + "_scoreable"] & available(df_eval, support_cols) & np.isfinite(pred)
    d = df_eval.loc[mask_all]
    y = d[target].to_numpy(float)
    p = pred[mask_all.to_numpy()]
    err = y - p
    m_pr = d.complete_run.to_numpy(bool)
    dp = d.loc[m_pr]
    yp, ep = y[m_pr], err[m_pr]
    all_grp = pd.DataFrame({"run": d.run_id.to_numpy(), "abs": np.abs(err)}).groupby("run").mean()
    if len(dp) == 0:
        return {
            "MAEE": np.nan, "RMSEE": np.nan, "MAEO": np.nan, "RMSEO": np.nan,
            "RE2": np.nan, "RO2": np.nan,
            "all_active_MAEE": float(all_grp["abs"].mean()) if len(all_grp) else np.nan,
            "all_active_MAEO": float(np.abs(err).mean()) if len(err) else np.nan,
            "all_active_origins": int(len(err)), "all_active_episodes": int(len(all_grp)),
            "n_episodes": 0, "n_origins": 0, "per_episode": pd.DataFrame(),
        }
    pr_grp = pd.DataFrame({"run": dp.run_id.to_numpy(), "batch": dp.batch_id.to_numpy(), "abs": np.abs(ep), "sq": ep ** 2}).groupby("run").agg(
        batch=("batch", "first"), mae=("abs", "mean"), mse=("sq", "mean"), n=("abs", "size")
    )
    ss_res_o = float(np.sum(ep ** 2))
    ss_tot_o = float(np.sum((yp - yp.mean()) ** 2))
    ro2 = 1.0 - ss_res_o / ss_tot_o if ss_tot_o > 0 else np.nan
    nr_arr = dp.groupby("run_id")["run_id"].transform("count").to_numpy(float)
    w_e = 1.0 / (len(pr_grp) * nr_arr)
    ybar_e = float(np.sum(w_e * yp))
    ss_tot_e = float(np.sum(w_e * (yp - ybar_e) ** 2))
    re2 = 1.0 - float(np.sum(w_e * ep ** 2)) / ss_tot_e if ss_tot_e > 0 else np.nan
    return {
        "MAEE": float(pr_grp["mae"].mean()),
        "RMSEE": float(np.sqrt(pr_grp["mse"].mean())),
        "MAEO": float(np.abs(ep).mean()),
        "RMSEO": float(np.sqrt(np.mean(ep ** 2))),
        "RE2": float(re2),
        "RO2": float(ro2),
        "all_active_MAEE": float(all_grp["abs"].mean()),
        "all_active_MAEO": float(np.abs(err).mean()),
        "all_active_origins": int(len(err)),
        "all_active_episodes": int(len(all_grp)),
        "n_episodes": int(len(pr_grp)),
        "n_origins": int(len(ep)),
        "per_episode": pr_grp,
    }


def cluster_boot(per_ref, per_cand, n_boot: int = 10000, seed: int = SEED):
    m = per_ref[["batch", "mae"]].join(per_cand[["mae"]], lsuffix="_ref", rsuffix="_cand", how="inner")
    m["diff"] = m["mae_ref"] - m["mae_cand"]
    pt = float(m["diff"].mean())
    clusters = sorted(m["batch"].unique())
    c_sums = np.array([m.loc[m["batch"] == c, "diff"].sum() for c in clusters])
    c_cnts = np.array([(m["batch"] == c).sum() for c in clusters])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(clusters), size=(n_boot, len(clusters)))
    bg = c_sums[idx].sum(axis=1) / c_cnts[idx].sum(axis=1)
    lo, hi = np.quantile(bg, [0.025, 0.975])
    return pt, float(lo), float(hi), len(clusters)


def fit_xgb(tr_df, ev_df, target, feat_cols, supp_cols, depth, n_est, t_mode, l_mode, w_mode):
    from threadpoolctl import threadpool_limits
    from xgboost import XGBRegressor
    keep = tr_df.current_active & tr_df[target + "_scoreable"] & available(tr_df, feat_cols) & available(tr_df, supp_cols)
    tr = tr_df.loc[keep]
    X_tr = tr[feat_cols].to_numpy(float)
    y_tr = tr[target].to_numpy(float) - (tr["p_lag0"].to_numpy(float) if t_mode == "delta" else 0.0)
    w_tr = make_weights(tr, w_mode)
    obj = "reg:absoluteerror" if l_mode == "L1" else "reg:squarederror"
    model = XGBRegressor(
        max_depth=depth, n_estimators=n_est, learning_rate=0.03,
        min_child_weight=10, reg_lambda=10, subsample=1.0, colsample_bytree=1.0,
        objective=obj, random_state=SEED, n_jobs=1, tree_method="hist",
    )
    with threadpool_limits(limits=1):
        model.fit(X_tr, y_tr, sample_weight=w_tr)
    ok = available(ev_df, feat_cols) & available(ev_df, supp_cols)
    out = np.full(len(ev_df), np.nan, dtype=float)
    pred_ok = model.predict(ev_df.loc[ok, feat_cols].to_numpy(float)).astype(float)
    out[ok] = (ev_df.loc[ok, "p_lag0"].to_numpy(float) + pred_ok) if t_mode == "delta" else pred_ok
    return out, int(len(tr)), int(tr["run_id"].nunique())


def select_xgb_cv(folds_cache, target, feat_cols, supp_cols, t_mode, l_mode, w_mode):
    best_spec, best_cv = None, np.inf
    for d, n_e in XGB_GRID:
        es, nr = 0.0, 0
        for tr_f, va_f in folds_cache:
            pr, _, _ = fit_xgb(tr_f, va_f, target, feat_cols, supp_cols, d, n_e, t_mode, l_mode, w_mode)
            sc = score_full(va_f, target, pr, supp_cols)
            if sc["n_episodes"] > 0:
                es += sc["MAEE"] * sc["n_episodes"]
                nr += sc["n_episodes"]
        cv = es / nr
        if cv < best_cv - 1e-12:
            best_cv, best_spec = cv, (d, n_e)
    return best_spec, float(best_cv)


def fit_l1_mlp_numpy(tr_df, ev_df, target, feat_cols, supp_cols, seeds=(42, 43, 44, 45, 46), epochs=120, batch_size=1024, lr=3e-3, wd=1e-3):
    from sklearn.preprocessing import StandardScaler
    """Exact L1 (MAE) 2-layer MLP (32, 16) with ReLU, Adam, and chronological early stopping across 5 seeds."""
    keep = tr_df.current_active & tr_df[target + "_scoreable"] & available(tr_df, feat_cols) & available(tr_df, supp_cols)
    tr = tr_df.loc[keep]
    X_raw = tr[feat_cols].to_numpy(float)
    y_raw = tr[target].to_numpy(float) - tr["p_lag0"].to_numpy(float)
    split = int(0.85 * len(X_raw))
    sc = StandardScaler()
    X_t = sc.fit_transform(X_raw[:split]); y_t = y_raw[:split]
    X_v = sc.transform(X_raw[split:]); y_v = y_raw[split:]
    ok = available(ev_df, feat_cols) & available(ev_df, supp_cols)
    X_ev = sc.transform(ev_df.loc[ok, feat_cols].to_numpy(float))
    p0_ev = ev_df.loc[ok, "p_lag0"].to_numpy(float)
    d_in = X_t.shape[1]

    seed_preds = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        W1 = rng.normal(0, np.sqrt(2.0 / d_in), size=(d_in, 32)); b1 = np.zeros(32)
        W2 = rng.normal(0, np.sqrt(2.0 / 32), size=(32, 16)); b2 = np.zeros(16)
        W3 = rng.normal(0, np.sqrt(2.0 / 16), size=(16, 1)); b3 = np.zeros(1)
        params = [W1, b1, W2, b2, W3, b3]
        m_adam = [np.zeros_like(p) for p in params]
        v_adam = [np.zeros_like(p) for p in params]
        best_val = np.inf; best_params = None; patience = 0; step = 0
        for _ in range(epochs):
            perm = rng.permutation(len(X_t))
            for i0 in range(0, len(X_t), batch_size):
                idx = perm[i0:i0 + batch_size]
                xb = X_t[idx]; yb = y_t[idx, None]
                z1 = xb @ W1 + b1; h1 = np.maximum(0.0, z1)
                z2 = h1 @ W2 + b2; h2 = np.maximum(0.0, z2)
                pred = h2 @ W3 + b3
                dpred = np.sign(pred - yb) / len(xb)
                gW3 = h2.T @ dpred + wd * W3; gb3 = dpred.sum(axis=0)
                dz2 = (dpred @ W3.T) * (z2 > 0)
                gW2 = h1.T @ dz2 + wd * W2; gb2 = dz2.sum(axis=0)
                dz1 = (dz2 @ W2.T) * (z1 > 0)
                gW1 = xb.T @ dz1 + wd * W1; gb1 = dz1.sum(axis=0)
                step += 1
                for pi, g in enumerate([gW1, gb1, gW2, gb2, gW3, gb3]):
                    m_adam[pi] = 0.9 * m_adam[pi] + 0.1 * g
                    v_adam[pi] = 0.999 * v_adam[pi] + 0.001 * (g * g)
                    mh = m_adam[pi] / (1.0 - 0.9 ** step)
                    vh = v_adam[pi] / (1.0 - 0.999 ** step)
                    params[pi] -= lr * mh / (np.sqrt(vh) + 1e-8)
            vh1 = np.maximum(0.0, X_v @ W1 + b1)
            vh2 = np.maximum(0.0, vh1 @ W2 + b2)
            vmae = float(np.mean(np.abs((vh2 @ W3 + b3).ravel() - y_v)))
            if vmae < best_val - 1e-5:
                best_val = vmae; best_params = [p.copy() for p in params]; patience = 0
            else:
                patience += 1
                if patience >= 12:
                    break
        W1, b1, W2, b2, W3, b3 = best_params
        epred = (np.maximum(0.0, np.maximum(0.0, X_ev @ W1 + b1) @ W2 + b2) @ W3 + b3).ravel()
        out = np.full(len(ev_df), np.nan, dtype=float)
        out[ok] = p0_ev + epred
        seed_preds.append(out)
    return seed_preds


def fit_stabilized_causal_rls_dryad(tr_df, ev_df, target, feat_cols, supp_cols, lam=0.995, gamma=0.015, p_cap=0.5):
    from sklearn.preprocessing import StandardScaler
    """Stabilized leaky causal online RLS on Dryad SWRO-UF (updates strictly on completed horizons)."""
    keep = tr_df.current_active & tr_df[target + "_scoreable"] & available(tr_df, feat_cols) & available(tr_df, supp_cols)
    tr = tr_df.loc[keep]
    sc = StandardScaler()
    X_tr = np.clip(sc.fit_transform(tr[feat_cols].to_numpy(float)), -5.0, 5.0)
    y_tr = tr[target].to_numpy(float) - tr["p_lag0"].to_numpy(float)
    X_tr_b = np.column_stack([np.ones(len(X_tr)), X_tr])
    reg = np.eye(X_tr_b.shape[1]) * 500.0; reg[0, 0] = 1e-2
    theta0 = np.linalg.solve(X_tr_b.T @ X_tr_b + reg, X_tr_b.T @ y_tr)
    theta = theta0.copy()
    P_cov = np.eye(X_tr_b.shape[1]) * 0.05

    ok = np.asarray(available(ev_df, feat_cols) & available(ev_df, supp_cols), dtype=bool)
    X_ev = np.full((len(ev_df), X_tr_b.shape[1]), np.nan)
    X_ev[ok, 0] = 1.0
    X_ev[ok, 1:] = np.clip(sc.transform(ev_df.loc[ok, feat_cols].to_numpy(float)), -5.0, 5.0)
    p0 = ev_df["p_lag0"].to_numpy(float)
    y_true = ev_df[target].to_numpy(float)
    act = ev_df["current_active"].to_numpy(bool)
    scorable = ev_df[target + "_scoreable"].to_numpy(bool)
    blocks = ev_df["time_block_id"].to_numpy()

    preds = np.full(len(ev_df), np.nan)
    for b_id in pd.unique(blocks):
        idx = np.where(blocks == b_id)[0]
        for pos, i in enumerate(idx):
            if pos >= 30:
                j = idx[pos - 30]
                if act[j] and scorable[j] and ok[j]:
                    xj = X_ev[j]; yj = y_true[j] - p0[j]
                    err = float(np.clip(yj - xj @ theta, -30.0, 30.0))
                    Px = P_cov @ xj
                    K = Px / (lam + float(xj @ Px))
                    theta = (1.0 - gamma) * (theta + K * err) + gamma * theta0
                    P_cov = (P_cov - np.outer(K, Px)) / lam
                    dmax = float(np.max(np.diag(P_cov)))
                    if dmax > p_cap:
                        P_cov *= (p_cap / dmax)
            if ok[i]:
                preds[i] = p0[i] + float(np.clip(X_ev[i] @ theta, -40.0, 40.0))
    return preds


def fit_stabilized_causal_rls_local(tr_df, ev_df, target, feat_cols, supp_cols, lam=0.995, reg_init=100.0, clip_err=20.0):
    from sklearn.preprocessing import StandardScaler
    """Stabilized leaky causal online RLS for quantized local SiC telemetry."""
    keep = tr_df.current_active & tr_df[target + "_scoreable"] & available(tr_df, feat_cols) & available(tr_df, supp_cols)
    tr = tr_df.loc[keep]
    sc = StandardScaler()
    X_tr = sc.fit_transform(tr[feat_cols].to_numpy(float))
    y_tr = tr[target].to_numpy(float) - tr["p_lag0"].to_numpy(float)
    X_tr_b = np.column_stack([np.ones(len(X_tr)), X_tr])
    d = X_tr_b.shape[1]
    reg = np.eye(d) * reg_init; reg[0, 0] = 1e-2
    theta0 = np.linalg.solve(X_tr_b.T @ X_tr_b + reg, X_tr_b.T @ y_tr)
    theta = theta0.copy(); P_cov = np.eye(d) * 0.05

    ok = available(ev_df, feat_cols) & available(ev_df, supp_cols)
    X_ev = np.full((len(ev_df), d), np.nan)
    X_ev[ok, 0] = 1.0
    X_ev[ok, 1:] = np.clip(sc.transform(ev_df.loc[ok, feat_cols].to_numpy(float)), -5.0, 5.0)
    p0_ev = ev_df["p_lag0"].to_numpy(float)
    y_ev_delta = ev_df[target].to_numpy(float) - p0_ev
    sc_ev = ev_df[target + "_scoreable"].to_numpy(bool) & ev_df["current_active"].to_numpy(bool) & ok
    ts_ns = pd.to_datetime(ev_df["timestamp"]).dt.as_unit("ns").astype("int64").to_numpy()
    out = np.full(len(ev_df), np.nan, dtype=float)
    queue = []; q_head = 0
    HORIZON_NS = 30 * 60 * 1_000_000_000
    for i in range(len(ev_df)):
        t_now = ts_ns[i]
        while q_head < len(queue) and queue[q_head][0] <= t_now:
            _, x_old, y_old = queue[q_head]; q_head += 1
            err_c = float(np.clip(y_old - float(x_old @ theta), -clip_err, clip_err))
            Px = P_cov @ x_old
            K = Px / (lam + float(x_old @ Px) + 1.0)
            theta = theta + K * err_c - 1e-4 * (theta - theta0)
            P_cov = (P_cov - np.outer(K, Px)) / lam
            diag_max = float(np.max(np.diag(P_cov)))
            if diag_max > 0.5:
                P_cov *= (0.5 / diag_max)
        if ok[i]:
            x_now = X_ev[i]
            out[i] = p0_ev[i] + float(np.clip(x_now @ theta, -150.0, 150.0))
            if sc_ev[i] and np.isfinite(y_ev_delta[i]):
                queue.append((t_now + HORIZON_NS, x_now, float(y_ev_delta[i])))
    return out


def alarm_and_early_warning_metrics(y_true, y_pred, p_now, run_ids, ts_ns, thr, p_max30=None) -> dict:
    """
    Threshold-monitoring metrics with physically consistent pre-episode inactive-state onset
    for both raw 1-min chattering and 3-min on-delay debouncing (guarantees Deb3_Chatter <= Chatter),
    plus point-level PreEx (P(t) < thr) and optional strict First-Passage PreEx (max(P[t-30..t]) < thr).
    """
    yt = y_true >= thr
    yp = y_pred >= thr
    tp = int(np.sum(yt & yp)); fn = int(np.sum(yt & ~yp))
    fp = int(np.sum(~yt & yp)); tn = int(np.sum(~yt & ~yp))
    mar = 100.0 * fn / (tp + fn) if (tp + fn) > 0 else 0.0
    far = 100.0 * fp / (fp + tn) if (fp + tn) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    flips = 0; flips_deb = 0; adj = 0
    yp_deb = np.zeros_like(yp, dtype=bool)
    for ep in pd.unique(run_ids):
        sel = np.flatnonzero(run_ids == ep)
        sel = sel[np.argsort(ts_ns[sel])]
        t_ep = ts_ns[sel]; st = yp[sel]
        consec = (np.diff(t_ep) == 60_000_000_000)
        adj += int(np.sum(consec)) + 1
        flips += int(st[0]) + int(np.sum(consec & (st[1:] != st[:-1])))
        run_cnt = 0
        st_d = np.zeros(len(sel), dtype=bool)
        for k in range(len(sel)):
            if k > 0 and (t_ep[k] - t_ep[k - 1] != 60_000_000_000):
                run_cnt = 0
            run_cnt = (run_cnt + 1) if st[k] else 0
            st_d[k] = (run_cnt >= 3)
        yp_deb[sel] = st_d
        flips_deb += int(st_d[0]) + int(np.sum(consec & (st_d[1:] != st_d[:-1])))

    assert flips_deb <= flips, f"On-delay monotonicity violated: {flips_deb} > {flips}"
    tp_d = int(np.sum(yt & yp_deb)); fn_d = int(np.sum(yt & ~yp_deb))
    fp_d = int(np.sum(~yt & yp_deb)); tn_d = int(np.sum(~yt & ~yp_deb))
    pr_d = tp_d / (tp_d + fp_d) if (tp_d + fp_d) > 0 else 0.0
    rc_d = tp_d / (tp_d + fn_d) if (tp_d + fn_d) > 0 else 0.0
    f1_d = 2 * pr_d * rc_d / (pr_d + rc_d) if (pr_d + rc_d) > 0 else 0.0

    op_days = len(y_true) / 1440.0
    pre = p_now < thr
    tp_e = int(np.sum(pre & yt & yp)); fn_e = int(np.sum(pre & yt & ~yp))
    fp_e = int(np.sum(pre & ~yt & yp)); tn_e = int(np.sum(pre & ~yt & ~yp))
    rec_e = 100.0 * tp_e / (tp_e + fn_e) if (tp_e + fn_e) > 0 else 0.0
    mar_e = 100.0 * fn_e / (tp_e + fn_e) if (tp_e + fn_e) > 0 else 0.0
    far_e = 100.0 * fp_e / (fp_e + tn_e) if (fp_e + tn_e) > 0 else 0.0

    df_e = pd.DataFrame({"ep": run_ids, "err": np.abs(y_true - y_pred)})
    res = {
        "n_origins": int(len(y_true)),
        "MAEE": round(float(df_e.groupby("ep")["err"].mean().mean()), 6),
        "MAEO": round(float(np.mean(np.abs(y_true - y_pred))), 6),
        "MAR_pct": round(mar, 2), "FAR_pct": round(far, 2), "F1": round(f1, 4),
        "Chatter_pct": round(100.0 * flips / adj, 2), "FN": fn, "FP": fp,
        "Deb3_MAR_pct": round(100.0 * fn_d / (tp_d + fn_d), 2) if (tp_d + fn_d) > 0 else 0.0,
        "Deb3_FAR_pct": round(100.0 * fp_d / (fp_d + tn_d), 2) if (fp_d + tn_d) > 0 else 0.0,
        "Deb3_F1": round(f1_d, 4),
        "Deb3_Chatter_pct": round(100.0 * flips_deb / adj, 2),
        "PreEx_Pos": int(tp_e + fn_e), "PreEx_TP": tp_e, "PreEx_FN": fn_e, "PreEx_FP": fp_e,
        "PreEx_Recall_pct": round(rec_e, 2), "PreEx_MAR_pct": round(mar_e, 2),
        "PreEx_FAR_pct": round(far_e, 2), "PreEx_FP_per_day": round(fp_e / op_days, 2),
    }
    if p_max30 is not None:
        rising_deb = np.zeros_like(yp_deb, dtype=bool)
        for ep in pd.unique(run_ids):
            sel = np.flatnonzero(run_ids == ep)
            sel = sel[np.argsort(ts_ns[sel])]
            t_ep = ts_ns[sel]; st_d = yp_deb[sel]
            for k in range(len(sel)):
                if st_d[k] and (k == 0 or (t_ep[k] - t_ep[k - 1] != 60_000_000_000) or not st_d[k - 1]):
                    rising_deb[sel[k]] = True
        fp_m = p_max30 < thr
        tp_f = int(np.sum(fp_m & yt & yp)); fn_f = int(np.sum(fp_m & yt & ~yp))
        fp_f = int(np.sum(fp_m & ~yt & yp))
        tp_fd = int(np.sum(fp_m & yt & yp_deb)); fn_fd = int(np.sum(fp_m & yt & ~yp_deb))
        fp_fd = int(np.sum(fp_m & ~yt & yp_deb))
        ann_fd = int(np.sum(fp_m & ~yt & rising_deb))
        tot_ann_fd = int(np.sum(~yt & rising_deb))
        res.update({
            "FirstPass_Pos": int(tp_f + fn_f), "FirstPass_TP": tp_f,
            "FirstPass_Recall_pct": round(100.0 * tp_f / (tp_f + fn_f), 2) if (tp_f + fn_f) > 0 else 0.0,
            "FirstPass_FP_per_day": round(fp_f / op_days, 2),
            "FirstPass_Deb3_Recall_pct": round(100.0 * tp_fd / (tp_fd + fn_fd), 2) if (tp_fd + fn_fd) > 0 else 0.0,
            "FirstPass_Deb3_Annunc_per_day": round(ann_fd / op_days, 2),
            "FirstPass_Deb3_Stand_min_per_day": round(fp_fd / op_days, 2),
            "Total_Deb3_False_Annunc_per_day": round(tot_ann_fd / op_days, 2),
            "Emp_Coverage_pct": round(float(100.0 * np.mean(np.asarray(y_true, float) <= np.asarray(y_pred, float))), 2),
        })
    return res


def maee(y_true, y_pred, run_ids) -> float:
    """Episode-equal MAE across complete active episodes (Eq. 2)."""
    y = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    rids = np.asarray(run_ids)
    ok = np.isfinite(y) & np.isfinite(yp)
    if not np.any(ok):
        return float("nan")
    s = pd.Series(np.abs(y[ok] - yp[ok])).groupby(rids[ok]).mean()
    return float(s.mean())


def load_dryad_processed(processed_dir) -> pd.DataFrame:
    """Load preprocessed Dryad SWRO-UF archive (public_minute.csv.gz + public_origins.csv.gz) with all causal features."""
    from pathlib import Path
    pdir = Path(processed_dir)
    min_p = pdir / "public_minute.csv.gz"
    ori_p = pdir / "public_origins.csv.gz"
    if not (min_p.is_file() and ori_p.is_file()):
        raise FileNotFoundError(
            f"Expected public_minute.csv.gz and public_origins.csv.gz in {pdir}. "
            "Generate them from the official Dryad archive (DOI: 10.5068/D1310B) via "
            "01_UF_Core_Forecasting/run.py public-process."
        )
    minute = pd.read_csv(min_p, parse_dates=["timestamp"])
    origins = pd.read_csv(ori_p, parse_dates=["timestamp"])
    warm = minute[
        minute.partition.eq("train")
        & minute.batch_id.str[2:].astype(int).le(20)
        & minute.clock_valid
        & minute.pq_finite
    ]
    p_cut = otsu(warm["pressure"]) if len(warm) else otsu(minute["pressure"])
    q_cut = otsu(warm["flow"]) if len(warm) else otsu(minute["flow"])

    mu20 = water_viscosity_pas(20.0)
    mu_t = water_viscosity_pas(minute["temperature"].where(minute["temperature_valid"]))
    valid_old = minute["pq_finite"] & minute["temperature_valid"] & minute["flow"].gt(1.0) & np.isfinite(mu_t)
    minute["rdarcy_old"] = np.where(valid_old, (minute["pressure"] / minute["flow"]) * (mu20 / mu_t), np.nan)
    q_eff = np.maximum(minute["flow"].to_numpy(float), 1.0)
    valid_pq = minute["pq_finite"]
    valid_new = valid_pq & minute["temperature_valid"] & np.isfinite(mu_t)
    minute["rpq"] = np.where(valid_pq, minute["pressure"].to_numpy(float) / q_eff, np.nan)
    minute["rdarcy"] = np.where(valid_new, (minute["pressure"].to_numpy(float) / q_eff) * (mu20 / mu_t.to_numpy(float)), np.nan)

    frames = []
    for block, g in minute.groupby("time_block_id", sort=False):
        g = g.sort_values("timestamp").reset_index(drop=True).copy()
        n = len(g)
        known = g.clock_valid & np.isfinite(g.pressure) & np.isfinite(g.flow)
        active = g.pressure.gt(p_cut) & g.flow.gt(q_cut)
        state = np.where(known, np.where(active, 1, 0), -1)
        g["current_active"] = state == 1
        change = np.r_[True, state[1:] != state[:-1]]
        g["run_id"] = [f"{block}_R{k:04d}" for k in np.cumsum(change)]
        starts = np.flatnonzero(change)
        ends = np.r_[starts[1:] - 1, n - 1]
        left = {g["run_id"].iloc[st]: (st > 0 and state[st - 1] == 0) for st in starts}
        right = {g["run_id"].iloc[st]: (en < n - 1 and state[en + 1] == 0) for st, en in zip(starts, ends)}
        g["complete_run"] = g["current_active"] & g["run_id"].map(left) & g["run_id"].map(right)
        g["t_active"] = compute_causal_t_active(g["current_active"].to_numpy(bool), max_bridge=2)
        feat = {}
        for col, pref in [
            ("pressure", "p"), ("flow", "q"), ("temperature", "temp"),
            ("rpq", "rpq"), ("rdarcy", "rdarcy"), ("rdarcy_old", "rdarcy_old"),
        ]:
            vals = g[col].to_numpy(float)
            if col == "temperature":
                vals = np.where(g["temperature_valid"].to_numpy(bool), vals, np.nan)
            feat.update(rolling_causal_features(vals, pref, active_mask=g["current_active"].to_numpy(bool)))
        frames.append(pd.concat([g, pd.DataFrame(feat, index=g.index)], axis=1))

    full = pd.concat(frames, ignore_index=True)
    m = origins.merge(full, on=["partition", "batch_id", "time_block_id", "timestamp"], how="left", suffixes=("", "_m"))
    m["batch_num"] = m["batch_id"].str[2:].astype(int)
    return m


def load_dryad_archive(dryad_root) -> pd.DataFrame:
    """Load processed Dryad archive directly or preprocess raw official Dryad folder via Module 01 run.py public-process."""
    import subprocess
    import sys
    from pathlib import Path
    droot = Path(dryad_root)
    if (droot / "public_minute.csv.gz").is_file() and (droot / "public_origins.csv.gz").is_file():
        return load_dryad_processed(droot)
    mod01 = Path(__file__).resolve().parents[1] / "01_UF_Core_Forecasting"
    cache_dir = droot / "_uf_audit_processed_dryad"
    if not ((cache_dir / "public_minute.csv.gz").is_file() and (cache_dir / "public_origins.csv.gz").is_file()):
        cache_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [sys.executable, str(mod01 / "run.py"), "public-process", "--public-dir", str(droot), "--out-dir", str(cache_dir)],
            cwd=str(mod01), check=True,
        )
    return load_dryad_processed(cache_dir)
