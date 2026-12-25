"""Closed-form sensing-resolution & coupled analog-noise scaling law (Eq. 12) and synthetic quantization audits."""
from __future__ import annotations

import numpy as np
import pandas as pd


def analytical_slope_snr(delta: float, dp_rms: float, sigma_analog: float = 0.0) -> float:
    """Closed-form two-point slope SNR (Eq. 12): 1 / sqrt(Pi_q^2 / 6 + 2 * Pi_sigma^2)."""
    if dp_rms <= 0:
        return 0.0
    pi_q = float(delta) / float(dp_rms)
    pi_s = float(sigma_analog) / float(dp_rms)
    denom = np.sqrt((pi_q ** 2) / 6.0 + 2.0 * (pi_s ** 2))
    return float(1.0 / denom) if denom > 0 else float("inf")


def quantization_snr_audit(
    pressure: np.ndarray,
    active_mask: np.ndarray,
    horizon: int = 30,
    steps: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0),
) -> tuple[dict, pd.DataFrame]:
    """Estimate native register step, 30-min signal RMS, Pi_q, flat-window share, and synthetic SNR curve."""
    p = np.asarray(pressure, float)
    act = np.asarray(active_mask, bool)
    ok = act & np.isfinite(p)
    # Estimate native minimum nonzero step
    diffs = np.abs(np.diff(p[ok]))
    nz = diffs[diffs > 1e-9]
    native_step = float(np.percentile(nz, 5)) if len(nz) > 0 else 0.0

    # Dual-active horizon increments
    n = len(p)
    if horizon >= n:
        return {"native_step_est": native_step, "dp_rms": np.nan, "native_Pi_q": np.nan, "native_flat_pct": np.nan}, pd.DataFrame()
    dual = ok[:-horizon] & ok[horizon:]
    dp = p[horizon:][dual] - p[:-horizon][dual]
    dp_rms = float(np.sqrt(np.mean(dp ** 2))) if len(dp) > 0 else np.nan
    native_flat = float(100.0 * np.mean(np.abs(dp) < 1e-12)) if len(dp) > 0 else np.nan
    native_pi_q = float(native_step / dp_rms) if np.isfinite(dp_rms) and dp_rms > 0 else np.nan

    rows = []
    if np.isfinite(dp_rms) and dp_rms > 0:
        p0 = p[:-horizon][dual]
        p1 = p[horizon:][dual]
        for d in steps:
            for mode in ("round", "floor"):
                if mode == "round":
                    q0 = np.round(p0 / d) * d
                    q1 = np.round(p1 / d) * d
                else:
                    q0 = np.floor(p0 / d) * d
                    q1 = np.floor(p1 / d) * d
                dq = q1 - q0
                err_rms = float(np.sqrt(np.mean((dq - dp) ** 2)))
                emp_snr = float(dp_rms / err_rms) if err_rms > 0 else float("inf")
                th_snr = analytical_slope_snr(d, dp_rms, 0.0)
                rows.append({
                    "mode": mode,
                    "delta": d,
                    "Pi_q": round(d / dp_rms, 4),
                    "theoretical_SNR": round(th_snr, 3),
                    "empirical_SNR": round(emp_snr, 3) if np.isfinite(emp_snr) else np.nan,
                    "rel_err_pct": round(100.0 * abs(emp_snr - th_snr) / th_snr, 2) if np.isfinite(emp_snr) and th_snr > 0 else np.nan,
                    "flat_window_pct": round(float(100.0 * np.mean(np.abs(dq) < 1e-12)), 2),
                })
    summary = {
        "native_step_est": round(native_step, 4),
        "dp_rms": round(dp_rms, 4) if np.isfinite(dp_rms) else np.nan,
        "native_Pi_q": round(native_pi_q, 4) if np.isfinite(native_pi_q) else np.nan,
        "native_flat_pct": round(native_flat, 2) if np.isfinite(native_flat) else np.nan,
        "recommended_control_max_step": round(0.071 * dp_rms, 3) if np.isfinite(dp_rms) else np.nan,
        "recommended_kinetics_max_step": round(0.007 * dp_rms, 3) if np.isfinite(dp_rms) else np.nan,
    }
    return summary, pd.DataFrame(rows)
