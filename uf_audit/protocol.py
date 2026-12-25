"""Causal regular-grid alignment (arbitrary --freq), active-episode segmentation, dual-target (Point/FMean) metrics (Eqs. 1-4), and A->B->C censoring audits (Eqs. 6-7)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def parse_freq_seconds(freq: str = "1min") -> float:
    """Convert a pandas frequency string (e.g. '30s', '1min', '5min', '15min') to positive seconds."""
    try:
        td = pd.to_timedelta(freq)
    except Exception as exc:
        raise ValueError(f"Unsupported sampling frequency '{freq}': {exc}") from exc
    sec = float(td.total_seconds())
    if not np.isfinite(sec) or sec <= 0:
        raise ValueError(f"Sampling frequency '{freq}' must resolve to a positive duration.")
    return sec


def align_to_regular_grid(
    df: pd.DataFrame,
    timestamp_col: str | None = "timestamp",
    pressure_col: str = "pressure",
    flow_col: str | None = None,
    freq: str = "1min",
) -> tuple[pd.DataFrame, dict]:
    """Parse timestamps, drop untimestamped/duplicate rows (last observation per bin), and reindex onto a regular `freq` grid inserting NaN on gaps (zero interpolation)."""
    if df is None or len(df) == 0:
        raise ValueError("Input telemetry DataFrame is empty.")
    if pressure_col not in df.columns:
        raise ValueError(f"Required pressure column '{pressure_col}' not found (columns: {list(df.columns)}).")

    step_sec = parse_freq_seconds(freq)
    n_raw = int(len(df))
    if not timestamp_col or timestamp_col not in df.columns:
        out = df.copy().reset_index(drop=True)
        out[pressure_col] = pd.to_numeric(out[pressure_col], errors="coerce")
        if flow_col and flow_col in out.columns:
            out[flow_col] = pd.to_numeric(out[flow_col], errors="coerce")
        return out, {
            "timestamp_aligned": False,
            "freq": freq,
            "step_seconds": step_sec,
            "n_raw_rows": n_raw,
            "n_untimestamped_dropped": 0,
            "n_duplicates_dropped": 0,
            "n_missing_steps_inserted": 0,
            "n_missing_minutes_inserted": 0,
            "n_grid_rows": int(len(out)),
        }

    work = df.copy()
    ts = pd.to_datetime(work[timestamp_col], errors="coerce")
    valid_ts = ts.notna()
    n_bad = int((~valid_ts).sum())
    work = work.loc[valid_ts].copy()
    if len(work) == 0:
        raise ValueError(f"Timestamp column '{timestamp_col}' contains no parseable timestamps.")

    work["_ts_grid"] = ts.loc[valid_ts].dt.floor(freq)
    work = work.sort_values("_ts_grid", kind="mergesort")
    n_before_dedup = len(work)
    work = work.drop_duplicates(subset=["_ts_grid"], keep="last")
    n_dups = int(n_before_dedup - len(work))

    t_start = work["_ts_grid"].iloc[0]
    t_end = work["_ts_grid"].iloc[-1]
    full_idx = pd.date_range(t_start, t_end, freq=freq)
    aligned = work.set_index("_ts_grid").reindex(full_idx)
    n_inserted = int(len(full_idx) - len(work))
    aligned[timestamp_col] = aligned.index
    aligned = aligned.reset_index(drop=True)

    aligned[pressure_col] = pd.to_numeric(aligned[pressure_col], errors="coerce")
    if flow_col and flow_col in aligned.columns:
        aligned[flow_col] = pd.to_numeric(aligned[flow_col], errors="coerce")

    meta = {
        "timestamp_aligned": True,
        "freq": freq,
        "step_seconds": step_sec,
        "n_raw_rows": n_raw,
        "n_untimestamped_dropped": n_bad,
        "n_duplicates_dropped": n_dups,
        "n_missing_steps_inserted": n_inserted,
        "n_missing_minutes_inserted": int(round(n_inserted * step_sec / 60.0)),
        "n_grid_rows": int(len(aligned)),
        "t_start": str(t_start),
        "t_end": str(t_end),
    }
    return aligned, meta


def align_to_1min_grid(
    df: pd.DataFrame,
    timestamp_col: str | None = "timestamp",
    pressure_col: str = "pressure",
    flow_col: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Backward-compatible wrapper for 1-min strict NaN-preserving timestamp alignment."""
    return align_to_regular_grid(
        df, timestamp_col=timestamp_col, pressure_col=pressure_col, flow_col=flow_col, freq="1min"
    )


def otsu_threshold(values, bins: int = 256) -> float:
    """Exact 256-bin Otsu thresholding on finite observations (Otsu, 1979)."""
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) < 2 or np.nanmin(a) == np.nanmax(a):
        return float(np.nanmedian(a)) if len(a) else 0.0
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


def segment_active_episodes(
    df: pd.DataFrame,
    pressure_col: str = "pressure",
    flow_col: str | None = None,
    p_cut: float | None = None,
    q_cut: float | None = None,
    otsu_scale: float = 1.0,
    max_bridge: int = 2,
    step_minutes: float = 1.0,
) -> tuple[pd.DataFrame, dict]:
    """Isolate active filtration episodes and causal elapsed cycle timers without look-ahead.

    When `p_cut` or `q_cut` is omitted, applies exact 256-bin Otsu thresholding across all finite
    observations (`otsu_scale=1.0`, matching Section 2.2), floored at 0.0 for bipolar reverse-backwash logs.
    `t_active` is recorded in physical elapsed minutes (`step_minutes` per grid step).
    """
    out = df.copy().reset_index(drop=True)
    p = pd.to_numeric(out[pressure_col], errors="coerce").to_numpy(dtype=float)
    finite_p = np.isfinite(p)
    if int(finite_p.sum()) < 2:
        raise ValueError(f"Pressure column '{pressure_col}' has fewer than 2 finite observations.")
    if p_cut is None:
        fin_vals = p[finite_p]
        if len(fin_vals) < 10:
            raise ValueError(f"Auto-Otsu segmentation requires >=10 finite observations (got {len(fin_vals)}); pass explicit p_cut.")
        raw_otsu = otsu_threshold(fin_vals)
        p_cut = max(0.0, raw_otsu * float(otsu_scale))

    if flow_col and flow_col in out.columns:
        q = pd.to_numeric(out[flow_col], errors="coerce").to_numpy(dtype=float)
        finite_q = np.isfinite(q)
        if q_cut is None:
            fin_q = q[finite_q]
            q_cut = max(0.0, otsu_threshold(fin_q) * float(otsu_scale)) if len(fin_q) > 10 else 0.0
        known = finite_p & finite_q
        active = known & (p > p_cut) & (q > q_cut)
    else:
        known = finite_p
        active = known & (p > p_cut)

    n = len(out)
    state = np.where(known, np.where(active, 1, 0), -1)
    change = np.r_[True, state[1:] != state[:-1]] if n > 0 else np.array([], dtype=bool)
    run_idx = np.cumsum(change)
    run_ids = np.array([f"EP_{k:05d}" for k in run_idx], dtype=object)
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:] - 1, n - 1] if len(starts) else np.array([], dtype=int)
    left_ok = {run_ids[st]: (st > 0 and state[st - 1] == 0) for st in starts}
    right_ok = {run_ids[st]: (en < n - 1 and state[en + 1] == 0) for st, en in zip(starts, ends)}

    # Strictly causal elapsed active duration in physical minutes (bridging <= max_bridge inactive steps)
    step_m = float(step_minutes)
    t_act = np.zeros(n, dtype=float)
    cur = 0.0
    gap = 0
    started = False
    for i in range(n):
        if active[i]:
            if not started or gap > max_bridge:
                cur = step_m
            else:
                cur += float(gap + 1) * step_m
            started = True
            gap = 0
            t_act[i] = cur
        else:
            gap += 1
            if gap > max_bridge:
                cur = 0.0
            t_act[i] = 0.0

    out["current_active"] = active
    out["run_id"] = run_ids
    out["complete_run"] = (
        active
        & pd.Series(run_ids).map(left_ok).to_numpy(bool)
        & pd.Series(run_ids).map(right_ok).to_numpy(bool)
    ) if n > 0 else np.array([], dtype=bool)
    out["t_active"] = t_act
    meta = {
        "n_rows": int(n),
        "n_active_rows": int(active.sum()),
        "p_cut": round(float(p_cut), 4),
        "q_cut": None if q_cut is None else round(float(q_cut), 4),
        "otsu_scale": float(otsu_scale),
        "step_minutes": step_m,
        "n_complete_episodes": int(pd.Series(run_ids[out["complete_run"].to_numpy(bool)]).nunique()) if n > 0 else 0,
    }
    return out, meta


def compute_horizon_targets(pressure: np.ndarray, horizon: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Point_h (P[t+h]) and FMean_h (mean of P[t+1..t+h], finite only if all h future steps are finite)."""
    p = np.asarray(pressure, dtype=float)
    n = len(p)
    y_pt = np.full(n, np.nan, dtype=float)
    y_fm = np.full(n, np.nan, dtype=float)
    if horizon <= 0 or horizon >= n:
        return y_pt, y_fm

    y_pt[:-horizon] = p[horizon:]
    fin = np.isfinite(p)
    p_zero = np.where(fin, p, 0.0)
    cs_p = np.r_[0.0, np.cumsum(p_zero)]
    cs_f = np.r_[0, np.cumsum(fin.astype(int))]
    win_sum = cs_p[horizon + 1:] - cs_p[1:n - horizon + 1]
    win_cnt = cs_f[horizon + 1:] - cs_f[1:n - horizon + 1]
    y_fm[:n - horizon] = np.where(win_cnt == horizon, win_sum / float(horizon), np.nan)
    return y_pt, y_fm


def unmasked_trailing_mean(pressure: np.ndarray, window: int) -> np.ndarray:
    """Standard trailing rolling mean including any inactive/backwash steps."""
    w = max(1, int(window))
    return pd.Series(np.asarray(pressure, float)).rolling(w, min_periods=w).mean().to_numpy(float)


def masked_trailing_mean(pressure: np.ndarray, active_mask: np.ndarray, window: int) -> np.ndarray:
    """Causal active-only trailing mean (Masked-HMean, Eq. 1) excluding inactive/backwash troughs."""
    w = max(1, int(window))
    p = np.asarray(pressure, float)
    a = np.asarray(active_mask, bool)
    p_act = np.where(a & np.isfinite(p), p, np.nan)
    return pd.Series(p_act).rolling(w, min_periods=1).mean().to_numpy(float)


def dual_weight_metrics(y_true: np.ndarray, y_pred: np.ndarray, run_ids: np.ndarray) -> dict:
    """Compute origin-equal and episode-equal MAE, RMSE_w, and R_w^2 (Eqs. 2-4)."""
    y = np.asarray(y_true, float)
    yp = np.asarray(y_pred, float)
    rids = np.asarray(run_ids)
    ok = np.isfinite(y) & np.isfinite(yp)
    y, yp, rids = y[ok], yp[ok], rids[ok]
    if len(y) == 0:
        return {"n_origins": 0, "n_episodes": 0, "MAE_O": np.nan, "MAE_E": np.nan, "RMSE_O": np.nan, "RMSE_E": np.nan, "RO2": np.nan, "RE2": np.nan}

    err = np.abs(y - yp)
    sq = (y - yp) ** 2
    df_e = pd.DataFrame({"rid": rids, "y": y, "err": err, "sq": sq})
    grp = df_e.groupby("rid", sort=False)
    nr = grp["y"].transform("count").to_numpy(float)
    R = int(grp.ngroups)
    w_o = np.full(len(y), 1.0 / len(y))
    w_e = 1.0 / (R * nr)

    def _w_metrics(w):
        mae = float(np.sum(w * err))
        rmse = float(np.sqrt(np.sum(w * sq)))
        ybar = float(np.sum(w * y))
        denom = float(np.sum(w * (y - ybar) ** 2))
        r2 = float(1.0 - np.sum(w * sq) / denom) if denom > 0 else np.nan
        return mae, rmse, r2

    mae_o, rmse_o, ro2 = _w_metrics(w_o)
    mae_e, rmse_e, re2 = _w_metrics(w_e)
    return {
        "n_origins": int(len(y)),
        "n_episodes": R,
        "MAE_O": mae_o,
        "MAE_E": mae_e,
        "RMSE_O": rmse_o,
        "RMSE_E": rmse_e,
        "RO2": ro2,
        "RE2": re2,
    }


def censoring_abc_audit(
    df: pd.DataFrame,
    pressure_col: str = "pressure",
    horizon: int = 30,
    targets: tuple[str, ...] = ("point", "fmean"),
    step_minutes: float = 1.0,
) -> pd.DataFrame:
    """Quantify ordered Stage A (full) -> Stage B (survivor-only) -> Stage C (transition-trimmed) censoring bias (Eqs. 6-7)."""
    p = pd.to_numeric(df[pressure_col], errors="coerce").to_numpy(dtype=float)
    act = df["current_active"].to_numpy(bool)
    comp = df["complete_run"].to_numpy(bool)
    rids = df["run_id"].to_numpy()
    n = len(df)

    h_steps = max(1, int(horizon))
    h_min_lbl = int(round(h_steps * step_minutes))
    w10 = max(1, int(round(10.0 / step_minutes)))
    w30 = max(1, int(round(30.0 / step_minutes)))
    hist_len = w30 + 1

    y_pt, y_fm = compute_horizon_targets(p, horizon=h_steps)
    target_map = {"point": (f"Point{h_min_lbl}", y_pt), "fmean": (f"FMean{h_min_lbl}", y_fm)}

    cs_inact = np.r_[0, np.cumsum((~act).astype(int))]
    cont_active = np.zeros(n, dtype=bool)
    if h_steps < n:
        inact_in_h = cs_inact[h_steps + 1:] - cs_inact[1:n - h_steps + 1]
        cont_active[:n - h_steps] = (inact_in_h == 0)

    preds = {
        "Persistence": p,
        "HMean10": unmasked_trailing_mean(p, w10),
        "HMean30": unmasked_trailing_mean(p, w30),
        "Masked_HMean10": masked_trailing_mean(p, act, w10),
        "Masked_HMean30": masked_trailing_mean(p, act, w30),
    }

    hist_ok = (pd.Series(np.isfinite(p).astype(int)).rolling(hist_len, min_periods=hist_len).sum().to_numpy() == hist_len)

    rows = []
    for tkey in targets:
        tlabel, y_tgt = target_map[tkey]
        m_a = comp & hist_ok & np.isfinite(p) & np.isfinite(y_tgt)
        if m_a.sum() == 0:
            continue
        m_c = m_a & cont_active
        surviving_rids = set(rids[m_c])
        m_b = m_a & np.isin(rids, list(surviving_rids))

        for model, pr in preds.items():
            ma = dual_weight_metrics(y_tgt[m_a], pr[m_a], rids[m_a])
            mb = dual_weight_metrics(y_tgt[m_b], pr[m_b], rids[m_b])
            mc = dual_weight_metrics(y_tgt[m_c], pr[m_c], rids[m_c])
            bias_pct = 100.0 * (mc["MAE_E"] - ma["MAE_E"]) / ma["MAE_E"] if np.isfinite(ma["MAE_E"]) and ma["MAE_E"] > 0 else np.nan
            rows.append({
                "target": tlabel,
                "model": model,
                "StageA_ep": ma["n_episodes"], "StageA_orig": ma["n_origins"],
                "StageA_MAEE": round(ma["MAE_E"], 4), "StageA_MAEO": round(ma["MAE_O"], 4),
                "StageB_ep": mb["n_episodes"], "StageB_orig": mb["n_origins"],
                "StageB_MAEE": round(mb["MAE_E"], 4) if np.isfinite(mb["MAE_E"]) else np.nan,
                "StageC_ep": mc["n_episodes"], "StageC_orig": mc["n_origins"],
                "StageC_MAEE": round(mc["MAE_E"], 4) if np.isfinite(mc["MAE_E"]) else np.nan,
                "C_minus_A_pct": round(bias_pct, 2) if np.isfinite(bias_pct) else np.nan,
                "episodes_dropped_pct": round(100.0 * (1.0 - mc["n_episodes"] / max(1, ma["n_episodes"])), 2),
            })
    return pd.DataFrame(rows)
