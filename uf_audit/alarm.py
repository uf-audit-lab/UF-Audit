"""ANSI/ISA-18.2 hysteresis deadband, monotone 3-min debouncing, strict first-passage scoring, and delayed Online ACI (Eqs. 10-11)."""
from __future__ import annotations

from collections import deque
import numpy as np
import pandas as pd


def apply_hysteresis_deadband(
    signal: np.ndarray,
    p_hi: float,
    deadband: float = 0.0,
    run_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Binary alarm state with hysteresis deadband D: triggers >= P_HI, clears < P_HI - D, resetting across episodes (Eq. 11)."""
    sig = np.asarray(signal, float)
    n = len(sig)
    out = np.zeros(n, dtype=bool)
    if deadband <= 0.0:
        return np.isfinite(sig) & (sig >= p_hi)
    rids = None if run_ids is None else np.asarray(run_ids)
    state = False
    clr = p_hi - deadband
    for i in range(n):
        if rids is not None and i > 0 and rids[i] != rids[i - 1]:
            state = False
        v = sig[i]
        if not np.isfinite(v):
            state = False
        elif not state and v >= p_hi:
            state = True
        elif state and v < clr:
            state = False
        out[i] = state
    return out


def monotone_deb3(raw_alarm: np.ndarray, run_ids: np.ndarray | None = None) -> np.ndarray:
    """Monotone 3-min on-delay debouncing initialized inactive and reset at each episode boundary (Eq. 11)."""
    a = np.asarray(raw_alarm, bool)
    n = len(a)
    out = np.zeros(n, dtype=bool)
    if n == 0:
        return out
    rids = None if run_ids is None else np.asarray(run_ids)
    streak = 0
    for i in range(n):
        if rids is not None and i > 0 and rids[i] != rids[i - 1]:
            streak = 0
        streak = (streak + 1) if a[i] else 0
        if streak >= 3:
            out[i] = True
    return out


def online_aci_upper_bound(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    alpha_target: float = 0.05,
    gamma: float = 0.01,
    window: int = 720,
    delay: int = 30,
    q_init: float = 0.0,
    init_res: np.ndarray | None = None,
) -> np.ndarray:
    """Strictly causal delay-resolved Online Adaptive Conformal Inference upper bound (Eq. 10), pre-seeded with calibration residuals."""
    y = np.asarray(y_true, float)
    yp = np.asarray(y_pred, float)
    n = len(y)
    u_hat = np.full(n, np.nan, dtype=float)
    if init_res is not None and len(init_res) > 0:
        fin = np.asarray(init_res, float)
        fin = fin[np.isfinite(fin)]
        res_hist: deque[float] = deque(fin[-window:].tolist(), maxlen=window)
        q_t = float(np.quantile(res_hist, min(1.0, max(0.0, 1.0 - alpha_target)))) if len(res_hist) else float(q_init)
    else:
        res_hist = deque(maxlen=window)
        q_t = float(q_init)
    alpha_t = float(alpha_target)
    for t in range(n):
        if t >= delay:
            k = t - delay
            if np.isfinite(y[k]) and np.isfinite(yp[k]) and np.isfinite(u_hat[k]):
                err_k = 1.0 if y[k] > u_hat[k] else 0.0
                alpha_t = float(np.clip(alpha_t + gamma * (alpha_target - err_k), 0.001, 0.50))
                res_hist.append(float(y[k] - yp[k]))
                q_t = float(np.quantile(res_hist, min(1.0, max(0.0, 1.0 - alpha_t))))
        if np.isfinite(yp[t]):
            u_hat[t] = yp[t] + q_t
    return u_hat


def isa182_alarm_audit(
    y_true: np.ndarray,
    p_now: np.ndarray,
    raw_alarm: np.ndarray,
    thr: float,
    safe_window: int = 30,
    run_ids: np.ndarray | None = None,
) -> dict:
    """Evaluate MAR, FAR, F1, raw/Deb3 chatter, strict episode-bounded safe-zone first-passage recall, and ISA-18.2 annunciations/day."""
    y = np.asarray(y_true, float)
    p = np.asarray(p_now, float)
    a_raw = np.asarray(raw_alarm, bool)
    rids = None if run_ids is None else np.asarray(run_ids)
    a_deb = monotone_deb3(a_raw, run_ids=rids)
    n = len(y)
    obs = y >= thr

    tp = int(np.sum(obs & a_deb))
    fn = int(np.sum(obs & (~a_deb)))
    fp = int(np.sum((~obs) & a_deb))
    tn = int(np.sum((~obs) & (~a_deb)))
    mar = 100.0 * fn / max(1, tp + fn)
    far = 100.0 * fp / max(1, fp + tn)
    f1 = 2.0 * tp / max(1, 2 * tp + fp + fn)

    # Episode-reset transitions (initialized inactive at each episode start -> strictly monotone deb_ch <= raw_ch)
    if rids is not None and n > 0:
        ep_start = np.r_[True, rids[1:] != rids[:-1]]
        prev_raw = np.where(ep_start, False, np.r_[False, a_raw[:-1]])
        prev_deb = np.where(ep_start, False, np.r_[False, a_deb[:-1]])
        raw_ch = 100.0 * np.mean(a_raw != prev_raw)
        deb_ch = 100.0 * np.mean(a_deb != prev_deb)
        rising = a_deb & (~prev_deb)
        p_max30 = (
            pd.Series(p)
            .groupby(rids, sort=False)
            .transform(lambda s: s.rolling(safe_window, min_periods=1).max())
            .to_numpy(float)
        )
    else:
        prev_raw = np.r_[False, a_raw[:-1]] if n > 0 else np.array([], dtype=bool)
        prev_deb = np.r_[False, a_deb[:-1]] if n > 0 else np.array([], dtype=bool)
        raw_ch = 100.0 * np.mean(a_raw != prev_raw) if n > 0 else 0.0
        deb_ch = 100.0 * np.mean(a_deb != prev_deb) if n > 0 else 0.0
        rising = (a_deb & (~prev_deb)) if n > 0 else np.array([], dtype=bool)
        p_max30 = pd.Series(p).rolling(safe_window, min_periods=1).max().to_numpy(float)

    safe = p_max30 < thr
    fp_pos = safe & obs
    fp_neg = safe & (~obs)
    fp_rec = 100.0 * np.sum(fp_pos & a_deb) / max(1, int(np.sum(fp_pos)))

    days = max(n / 1440.0, 1e-6)
    tot_false_annunc_d = float(np.sum(rising & (~obs)) / days)
    safe_false_annunc_d = float(np.sum(rising & fp_neg) / days)
    safe_stand_min_d = float(np.sum(a_deb & fp_neg) / days)
    return {
        "F1": round(f1, 4),
        "MAR_pct": round(mar, 2),
        "FAR_pct": round(far, 2),
        "Raw_Chatter_pct": round(raw_ch, 3),
        "Deb3_Chatter_pct": round(deb_ch, 3),
        "FirstPass_Pos": int(np.sum(fp_pos)),
        "FirstPass_Deb3_Recall_pct": round(fp_rec, 2),
        "Safe_False_Annunc_per_day": round(safe_false_annunc_d, 3),
        "AllDay_False_Annunc_per_day": round(tot_false_annunc_d, 3),
        "Safe_Standing_min_per_day": round(safe_stand_min_d, 2),
    }
