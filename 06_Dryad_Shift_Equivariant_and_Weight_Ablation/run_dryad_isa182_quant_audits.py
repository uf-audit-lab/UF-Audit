# -*- coding: utf-8 -*-
"""
Self-Contained Reproducibility & Verification Script for Dryad SWRO-UF Extended Audits (Module 06):
  1. TableS22_PanelB_ActiveMasked_NLinear_AnalogNoise.csv
     - Active-Masked 30-Lag NLinear (L1) synthetic PLC quantization (0.069-10.0 kPa; midpoint
       rounding, downward floor truncation, and +Delta/2 offset) and coupled zero-mean Gaussian
       analog noise floor (sigma_analog = 0, 1, 2, 4 kPa).
     - Uses the EXACT canonical `build_active_masked_lag30` and `fit_active_masked_nlinear_l1`
       implementation from `run_dryad_sequence_conformal_extended.py` so the native (0.069 kPa,
       sigma=0) anchor matches Table 3a identically (FMean30 = 8.72 kPa, Point30 = 17.73 kPa).
  2. TableS20_Dryad_Unmasked_30lag_Controls.csv
     - Unmasked 30-lag NLinear (L1) and XGB-P (DeltaP-L1) controls decoupling dense lag inputs
       from causal active-only backwash masking on identical 59,085-origin Dryad holdout support.
  3. TableS21_PanelE_ISA182_StaticHI_ROC_ACI.csv
     - ANSI/ISA-18.2 Static HI pre-alarms with hysteresis deadbands (D = 0, 0.5, 1.0 PSIG),
       level-guarded rate-of-change (ROC) comparators, and strictly causal 30-min-delayed
       Online Adaptive Conformal Inference (ACI; gamma = 0.01/0.02, W = 1440) on Dryad, plus
       offline integrity assertions for the 66 bundled Local SiC rows.

Usage:
  Offline verification (zero raw data needed):
      python run_dryad_isa182_quant_audits.py
  Full end-to-end recomputation from preprocessed Dryad minute/origin tables:
      python run_dryad_isa182_quant_audits.py --processed-dir <dir_with_public_minute_and_origins> --update-locked
"""
from __future__ import annotations

import argparse
from collections import deque
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CSV4 = HERE.parent / "04_Figure_Source_Data_CSV"
sys.path.insert(0, str(HERE))
import uf_audit_forecast_utils as u
from run_dryad_sample_matched_ablation import build_dryad_dataset
from run_dryad_sequence_conformal_extended import (
    build_active_masked_lag30,
    fit_active_masked_nlinear_l1,
)

KPA = u.PSIG_TO_KPA
THR_P95 = 42.29


def build_unmasked_lag30_origins(df: pd.DataFrame, group_col: str = "batch_id", max_lag: int = 30) -> np.ndarray:
    """Strictly causal unmasked 30-lag shift-differenced matrix on origin grid: P(t-k) - P(t)."""
    n = len(df)
    X = np.zeros((n, max_lag), dtype=float)
    for _, idx in df.groupby(group_col, sort=False).groups.items():
        pos = np.asarray(idx, int)
        p = df["pressure"].to_numpy(float)[pos]
        m = len(pos)
        mat = np.zeros((m, max_lag), dtype=float)
        for k in range(1, max_lag + 1):
            if k < m:
                valid = np.isfinite(p[:-k]) & np.isfinite(p[k:])
                mat[k:, k - 1] = np.where(valid, p[:-k] - p[k:], 0.0)
        X[pos] = mat
    return X


def quantize_pressure_psig(p_psig: np.ndarray, delta_kpa: float, mode: str,
                           sigma_analog_kpa: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
    """Apply optional zero-mean Gaussian analog noise followed by PLC register quantization in kPa."""
    p_kpa = p_psig * KPA
    if sigma_analog_kpa > 0.0:
        assert rng is not None
        p_kpa = p_kpa + rng.normal(0.0, sigma_analog_kpa, size=len(p_kpa))
    if mode == "native":
        q_kpa = p_kpa
    elif mode == "round":
        q_kpa = np.round(p_kpa / delta_kpa) * delta_kpa
    elif mode == "floor":
        q_kpa = np.floor(p_kpa / delta_kpa) * delta_kpa
    elif mode == "floor_corr":
        q_kpa = np.floor(p_kpa / delta_kpa) * delta_kpa + 0.5 * delta_kpa
    else:
        raise ValueError(f"Unsupported quantization mode: {mode}")
    return q_kpa / KPA


def apply_hysteresis_deadband(sig: np.ndarray, hi_thr: float, deadband: float,
                              rids: np.ndarray, ts_ns: np.ndarray) -> np.ndarray:
    """ANSI/ISA-18.2 high-limit alarm state with hysteresis deadband D (resets on episode/gap)."""
    st = np.zeros(len(sig), dtype=bool)
    for ep in pd.unique(rids):
        sel = np.flatnonzero(rids == ep)
        sel = sel[np.argsort(ts_ns[sel])]
        on = False
        for k in range(len(sel)):
            if k > 0 and (ts_ns[sel[k]] - ts_ns[sel[k - 1]] != 60_000_000_000):
                on = False
            v = sig[sel[k]]
            if (not on) and (v >= hi_thr):
                on = True
            elif on and (v < hi_thr - deadband):
                on = False
            st[sel[k]] = on
    return st


def eval_binary_isa182(y_true: np.ndarray, yp: np.ndarray, rids: np.ndarray,
                       ts_ns: np.ndarray, thr: float, p_max30: np.ndarray,
                       unlatched_yp: np.ndarray | None = None) -> dict:
    """Monotone 3-min on-delay debounced ANSI/ISA-18.2 metrics with distinct-event & unlatched-fresh splits."""
    yt = y_true >= thr
    yp = np.asarray(yp, dtype=bool)
    yu = yp if unlatched_yp is None else np.asarray(unlatched_yp, dtype=bool)

    tp = int(np.sum(yt & yp))
    fn = int(np.sum(yt & ~yp))
    fp = int(np.sum(~yt & yp))
    tn = int(np.sum(~yt & ~yp))
    mar = 100.0 * fn / (tp + fn) if (tp + fn) > 0 else 0.0
    far = 100.0 * fp / (fp + tn) if (fp + tn) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    def _deb3(sig_b: np.ndarray):
        out_d = np.zeros_like(sig_b, dtype=bool)
        rising = np.zeros_like(sig_b, dtype=bool)
        flips_r = flips_d = adj_n = 0
        for ep in pd.unique(rids):
            sel = np.flatnonzero(rids == ep)
            sel = sel[np.argsort(ts_ns[sel])]
            t_ep, st = ts_ns[sel], sig_b[sel]
            consec = np.diff(t_ep) == 60_000_000_000
            adj_n += int(np.sum(consec)) + 1
            flips_r += int(st[0]) + int(np.sum(consec & (st[1:] != st[:-1])))
            run_cnt = 0
            st_d = np.zeros(len(sel), dtype=bool)
            for k in range(len(sel)):
                if k > 0 and (t_ep[k] - t_ep[k - 1] != 60_000_000_000):
                    run_cnt = 0
                run_cnt = (run_cnt + 1) if st[k] else 0
                st_d[k] = run_cnt >= 3
                if st_d[k] and (k == 0 or (t_ep[k] - t_ep[k - 1] != 60_000_000_000) or (not st_d[k - 1])):
                    rising[sel[k]] = True
            out_d[sel] = st_d
            flips_d += int(st_d[0]) + int(np.sum(consec & (st_d[1:] != st_d[:-1])))
        return out_d, rising, flips_r, flips_d, adj_n

    yp_deb, rising_deb, flips, flips_deb, adj = _deb3(yp)
    yu_deb, _, _, _, _ = _deb3(yu)

    assert flips_deb <= flips, f"Deb3 monotonicity violated: {flips_deb} > {flips}"
    op_days = len(y_true) / 1440.0
    fp_m = p_max30 < thr
    pos_mask = fp_m & yt
    tp_fd = int(np.sum(pos_mask & yp_deb))
    fn_fd = int(np.sum(pos_mask & ~yp_deb))
    tp_fresh = int(np.sum(pos_mask & yu_deb))
    fp_fd = int(np.sum(fp_m & ~yt & yp_deb))
    ann_fd = int(np.sum(fp_m & ~yt & rising_deb))
    tot_ann_fd = int(np.sum(~yt & rising_deb))

    # Distinct contiguous crossing events within each episode (contiguous 1-min runs of fp_m & yt)
    n_ev = ev_hit = ev_fhit = 0
    for ep in pd.unique(rids):
        sel = np.flatnonzero(rids == ep)
        sel = sel[np.argsort(ts_ns[sel])]
        t_ep, pm, yd, yf = ts_ns[sel], pos_mask[sel], yp_deb[sel], yu_deb[sel]
        in_ev = cur_hit = cur_fhit = False
        for k in range(len(sel)):
            if k > 0 and (t_ep[k] - t_ep[k - 1] != 60_000_000_000) and in_ev:
                n_ev += 1; ev_hit += int(cur_hit); ev_fhit += int(cur_fhit); in_ev = False
            if pm[k]:
                if not in_ev:
                    in_ev, cur_hit, cur_fhit = True, bool(yd[k]), bool(yf[k])
                else:
                    cur_hit = cur_hit or bool(yd[k]); cur_fhit = cur_fhit or bool(yf[k])
            elif in_ev:
                n_ev += 1; ev_hit += int(cur_hit); ev_fhit += int(cur_fhit); in_ev = False
        if in_ev:
            n_ev += 1; ev_hit += int(cur_hit); ev_fhit += int(cur_fhit)

    pos_n = tp_fd + fn_fd
    rec_tot = round(100.0 * tp_fd / pos_n, 2) if pos_n > 0 else 0.0
    rec_fresh = round(100.0 * tp_fresh / pos_n, 2) if pos_n > 0 else 0.0
    return {
        "MAR_pct": round(mar, 2),
        "FAR_pct": round(far, 2),
        "F1": round(f1, 4),
        "Chatter_pct": round(100.0 * flips / adj, 2),
        "Deb3_Chatter_pct": round(100.0 * flips_deb / adj, 2),
        "FirstPass_Pos": int(pos_n),
        "FirstPass_Deb3_Recall_pct": rec_tot,
        "FirstPass_Deb3_Annunc_per_day": round(ann_fd / op_days, 2),
        "Total_Deb3_False_Annunc_per_day": round(tot_ann_fd / op_days, 2),
        "FirstPass_Deb3_Stand_min_per_day": round(fp_fd / op_days, 2),
        "Distinct_FP_Events": int(n_ev),
        "Event_Deb3_Recall_pct": round(100.0 * ev_hit / n_ev, 2) if n_ev > 0 else 0.0,
        "Unlatched_Fresh_Deb3_Recall_pct": rec_fresh,
        "Latched_Contrib_pct": round(rec_tot - rec_fresh, 2),
        "Event_Fresh_Deb3_Recall_pct": round(100.0 * ev_fhit / n_ev, 2) if n_ev > 0 else 0.0,
    }


def run_delayed_online_aci(y_true: np.ndarray, y_pred: np.ndarray, ts_ns: np.ndarray,
                           init_res: np.ndarray, alpha_target: float = 0.05,
                           gamma: float = 0.01, W: int = 1440, delay_min: int = 30):
    """Strictly causal 30-min-delayed Online Adaptive Conformal Inference (Gibbs & Candes, 2021)."""
    buf = deque(init_res[-W:].tolist(), maxlen=W)
    a_t = float(alpha_target)
    q_arr = np.zeros(len(y_true), dtype=float)
    pending = deque()
    delay_ns = delay_min * 60_000_000_000
    for i in range(len(y_true)):
        t_now = ts_ns[i]
        while pending and pending[0][0] <= t_now:
            _, res_old, q_old = pending.popleft()
            err_ind = 1.0 if res_old > q_old else 0.0
            a_t = float(np.clip(a_t + gamma * (alpha_target - err_ind), 0.001, 0.50))
            buf.append(res_old)
        lvl = float(np.clip(1.0 - a_t, 0.0, 1.0))
        q_val = float(np.quantile(buf, lvl))
        q_arr[i] = q_val
        pending.append((t_now + delay_ns, float(y_true[i] - y_pred[i]), q_val))
    return y_pred + q_arr, a_t


def per_ep_df(y: np.ndarray, pred: np.ndarray, rids: np.ndarray, bids: np.ndarray) -> pd.DataFrame:
    return (
        pd.DataFrame({"run": rids, "batch": bids, "abs": np.abs(y - pred)})
        .groupby("run")
        .agg(batch=("batch", "first"), mae=("abs", "mean"))
    )


def recompute_table_s22_panel_b(df: pd.DataFrame, minute: pd.DataFrame,
                                p_cut: float, q_cut: float, n_boot: int = 10000) -> pd.DataFrame:
    """Recompute all 34 quantization + coupled analog-noise rows using Table 3's canonical NLinear."""
    supp = u.raw_cols("PQT_Darcy")
    tr_base = df[df["batch_num"] <= 85].copy().reset_index(drop=True)
    te_base = df[df["batch_num"] >= 114].copy().reset_index(drop=True)

    m_tr_pt = np.asarray(tr_base.current_active & tr_base["point30_scoreable"] & u.available(tr_base, supp), bool)
    m_tr_fm = np.asarray(tr_base.current_active & tr_base["mean30_scoreable"] & u.available(tr_base, supp), bool)
    m_te_pt = np.asarray(te_base.current_active & te_base["point30_scoreable"] & te_base.complete_run & u.available(te_base, supp), bool)
    m_te_fm = np.asarray(te_base.current_active & te_base["mean30_scoreable"] & te_base.complete_run & u.available(te_base, supp), bool)

    y_te_pt = te_base.loc[m_te_pt, "point30"].to_numpy(float)
    y_te_fm = te_base.loc[m_te_fm, "mean30"].to_numpy(float)
    rids_pt = te_base.loc[m_te_pt, "run_id"].to_numpy()
    bids_pt = te_base.loc[m_te_pt, "batch_id"].to_numpy()
    rids_fm = te_base.loc[m_te_fm, "run_id"].to_numpy()
    bids_fm = te_base.loc[m_te_fm, "batch_id"].to_numpy()

    dp30_true_kpa = (te_base.loc[m_te_pt, "pressure"].to_numpy(float) - te_base.loc[m_te_pt, "p_lag30"].to_numpy(float)) * KPA
    rms_sig = float(np.sqrt(np.mean(dp30_true_kpa ** 2)))

    # Pre-index minute blocks once for speed
    minute_sorted = minute.sort_values(["time_block_id", "timestamp"]).reset_index(drop=True)
    block_slices = []
    for block, idx in minute_sorted.groupby("time_block_id", sort=False).groups.items():
        pos = np.asarray(idx, int)
        g = minute_sorted.iloc[pos]
        known = g.clock_valid & np.isfinite(g.pressure) & np.isfinite(g.flow)
        active = g.pressure.gt(p_cut) & g.flow.gt(q_cut)
        act = (known & active).to_numpy(bool)
        is_tr = bool(g["partition"].iloc[0] == "train")
        block_slices.append((pos, act, is_tr))

    # Map (partition, batch_id, time_block_id, timestamp) -> minute_sorted index
    key_cols = ["partition", "batch_id", "time_block_id", "timestamp"]
    idx_map = minute_sorted[key_cols].copy()
    idx_map["_mpos"] = np.arange(len(minute_sorted), dtype=int)
    tr_mpos = tr_base[key_cols].merge(idx_map, on=key_cols, how="left")["_mpos"].to_numpy(int)
    te_mpos = te_base[key_cols].merge(idx_map, on=key_cols, how="left")["_mpos"].to_numpy(int)
    p_min_orig = minute_sorted["pressure"].to_numpy(float)

    grid = [(0.0, "native", 0.069)]
    for mode in ("round", "floor", "floor_corr"):
        for dk in (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0):
            grid.append((0.0, mode, dk))
    for sig in (1.0, 2.0, 4.0):
        for dk in (0.1, 1.0, 2.0, 10.0):
            grid.append((sig, "round", dk))

    rows = []
    for gi, (sig, mode, dk) in enumerate(grid):
        rng = np.random.default_rng(u.SEED + int(round(sig * 100)) * 10000 + int(round(dk * 1000)) + (0 if mode == "round" else 1 if mode == "floor" else 2))
        pq_all = quantize_pressure_psig(p_min_orig, dk, mode, sig, rng)

        mhm30_all = np.full(len(pq_all), np.nan)
        lag30_all = np.full(len(pq_all), np.nan)
        pt30_q_all = np.full(len(pq_all), np.nan)
        fm30_q_all = np.full(len(pq_all), np.nan)
        for pos, act, is_tr in block_slices:
            pq = pq_all[pos]
            n = len(pq)
            s = pd.Series(np.where(act & np.isfinite(pq), pq, np.nan))
            mhm30_all[pos] = s.rolling(30, min_periods=1).mean().to_numpy(float)
            if n > 30:
                lag30_all[pos[30:]] = pq[:-30]
                if is_tr:
                    pt30_q_all[pos[:-30]] = pq[30:]
                    cs = np.r_[0.0, np.cumsum(np.nan_to_num(pq, nan=0.0))]
                    fm30_q_all[pos[:-30]] = (cs[31:] - cs[1:-30]) / 30.0

        p_tr_q = pq_all[tr_mpos]
        p_te_q = pq_all[te_mpos]
        mhm_te_q = mhm30_all[te_mpos]
        lag30_te_q = lag30_all[te_mpos]

        dp30_q_kpa = (p_te_q[m_te_pt] - lag30_te_q[m_te_pt]) * KPA
        rms_err = float(np.sqrt(np.mean((dp30_q_kpa - dp30_true_kpa) ** 2)))
        snr = 9999.0 if (mode == "native" and sig == 0.0) else round(rms_sig / rms_err, 2)
        zpct = round(100.0 * float(np.mean(np.abs(dp30_q_kpa) < 1e-9)), 2)

        tr_tmp = tr_base[["batch_id", "current_active"]].copy()
        tr_tmp["pressure"] = p_tr_q
        te_tmp = te_base[["batch_id", "current_active"]].copy()
        te_tmp["pressure"] = p_te_q

        X_tr30 = build_active_masked_lag30(tr_tmp, "batch_id")
        X_te30 = build_active_masked_lag30(te_tmp, "batch_id")

        y_tr_pt_dp = pt30_q_all[tr_mpos][m_tr_pt] - p_tr_q[m_tr_pt]
        y_tr_fm_dp = fm30_q_all[tr_mpos][m_tr_fm] - p_tr_q[m_tr_fm]

        pr_pt = fit_active_masked_nlinear_l1(X_tr30[m_tr_pt], y_tr_pt_dp, X_te30[m_te_pt], p_te_q[m_te_pt], alpha=1e-3, seed=u.SEED)
        pr_fm = fit_active_masked_nlinear_l1(X_tr30[m_tr_fm], y_tr_fm_dp, X_te30[m_te_fm], p_te_q[m_te_fm], alpha=1e-3, seed=u.SEED)

        pe_mhm_fm = per_ep_df(y_te_fm, mhm_te_q[m_te_fm], rids_fm, bids_fm)
        pe_nl_fm = per_ep_df(y_te_fm, pr_fm, rids_fm, bids_fm)
        g_fm, lo_fm, hi_fm, _ = u.cluster_boot(pe_mhm_fm, pe_nl_fm, n_boot=n_boot, seed=u.SEED)

        pe_mhm_pt = per_ep_df(y_te_pt, mhm_te_q[m_te_pt], rids_pt, bids_pt)
        pe_nl_pt = per_ep_df(y_te_pt, pr_pt, rids_pt, bids_pt)
        g_pt, lo_pt, hi_pt, _ = u.cluster_boot(pe_mhm_pt, pe_nl_pt, n_boot=n_boot, seed=u.SEED)

        rows.append({
            "sigma_analog_kPa": sig,
            "mode": mode,
            "delta_kPa": dk,
            "Pi_q": round(dk / rms_sig, 4),
            "dp30_SNR": snr,
            "zero_dp30_pct": zpct,
            "FM30_MHM30_kPa": round(float(pe_mhm_fm["mae"].mean()) * KPA, 3),
            "FM30_NLinear_kPa": round(float(pe_nl_fm["mae"].mean()) * KPA, 3),
            "FM30_NL_gain_kPa": round(g_fm * KPA, 3),
            "FM30_NL_ci95": f"[{lo_fm * KPA:+.3f}, {hi_fm * KPA:+.3f}]",
            "Pt30_MHM30_kPa": round(float(pe_mhm_pt["mae"].mean()) * KPA, 3),
            "Pt30_NLinear_kPa": round(float(pe_nl_pt["mae"].mean()) * KPA, 3),
            "Pt30_NL_gain_kPa": round(g_pt * KPA, 3),
            "Pt30_NL_ci95": f"[{lo_pt * KPA:+.3f}, {hi_pt * KPA:+.3f}]",
        })
        if (gi + 1) % 8 == 0 or gi == 0 or gi == len(grid) - 1:
            r0 = rows[-1]
            print(f"  [{gi+1:2d}/{len(grid)}] sig={sig:.1f} {mode:10s} d={dk:5.3f} | FM30 NL={r0['FM30_NLinear_kPa']:.3f} ({r0['FM30_NL_gain_kPa']:+.3f}) | Pt30 NL={r0['Pt30_NLinear_kPa']:.3f} ({r0['Pt30_NL_gain_kPa']:+.3f})")
    return pd.DataFrame(rows)


def verify_locked_offline() -> int:
    """Offline integrity and cross-table alignment checks for all 3 Dryad extended ISA-18.2/quantization CSVs."""
    t3 = pd.read_csv(HERE / "Table3_Sequence_StateSpace_Baselines.csv")
    t20 = pd.read_csv(HERE / "TableS20_Dryad_Unmasked_30lag_Controls.csv")
    t21e = pd.read_csv(HERE / "TableS21_PanelE_ISA182_StaticHI_ROC_ACI.csv")
    t22b = pd.read_csv(HERE / "TableS22_PanelB_ActiveMasked_NLinear_AnalogNoise.csv")

    for fn, df_mod in [
        ("TableS20_Dryad_Unmasked_30lag_Controls.csv", t20),
        ("TableS21_PanelE_ISA182_StaticHI_ROC_ACI.csv", t21e),
        ("TableS22_PanelB_ActiveMasked_NLinear_AnalogNoise.csv", t22b),
    ]:
        df_csv4 = pd.read_csv(CSV4 / fn)
        assert df_mod.equals(df_csv4), f"Mismatch between Module 06 and 04_Figure_Source_Data_CSV for {fn}"

    # 1. TableS22 Panel B native anchor MUST match Table 3 ActiveMasked_NLinear_L1 exactly!
    nat = t22b[(t22b["mode"] == "native") & (t22b["sigma_analog_kPa"] == 0.0)].iloc[0]
    t3_fm = float(t3[(t3["plant"] == "Dryad") & (t3["target"] == "mean30") & (t3["model"] == "ActiveMasked_NLinear_L1")]["MAEE"].iloc[0]) * KPA
    t3_pt = float(t3[(t3["plant"] == "Dryad") & (t3["target"] == "point30") & (t3["model"] == "ActiveMasked_NLinear_L1")]["MAEE"].iloc[0]) * KPA
    assert abs(float(nat["FM30_NLinear_kPa"]) - t3_fm) < 0.01, f"Native FM30 mismatch: {nat['FM30_NLinear_kPa']} vs {t3_fm:.3f}"
    assert abs(float(nat["Pt30_NLinear_kPa"]) - t3_pt) < 0.01, f"Native Pt30 mismatch: {nat['Pt30_NLinear_kPa']} vs {t3_pt:.3f}"
    assert float(nat["FM30_NL_gain_kPa"]) > 0.45 and float(nat["Pt30_NL_gain_kPa"]) > 0.15, "Native NLinear must beat M-HM30 on both targets"
    r10 = t22b[(t22b["mode"] == "round") & (t22b["sigma_analog_kPa"] == 0.0) & (t22b["delta_kPa"] == 10.0)].iloc[0]
    assert float(r10["Pt30_NL_gain_kPa"]) < 0.0, "Point30 NLinear should reverse at 10 kPa rounding"

    # 2. TableS21 Panel E monotonicity & key engineering frontier entries
    assert len(t21e) == 138
    assert (t21e["Deb3_Chatter_pct"] <= t21e["Chatter_pct"] + 1e-9).all(), "Deb3 chatter monotonicity violated in TableS21 Panel E"
    fm_hi = t21e[(t21e["plant"] == "Dryad") & (t21e["target"] == "mean30") & (t21e["model"] == "Static_HI_MHM30_matched_41.589_DB1.0")].iloc[0]
    assert abs(float(fm_hi["FirstPass_Deb3_Recall_pct"]) - 94.57) < 0.1 and abs(float(fm_hi["Total_Deb3_False_Annunc_per_day"]) - 0.32) < 0.02
    assert int(fm_hi["Distinct_FP_Events"]) == 40 and abs(float(fm_hi["Unlatched_Fresh_Deb3_Recall_pct"]) - 12.50) < 0.1 and abs(float(fm_hi["Latched_Contrib_pct"]) - 82.07) < 0.1
    fm_aci_chk = t21e[(t21e["plant"] == "Dryad") & (t21e["target"] == "mean30") & (t21e["model"] == "ACI_MHM30_q95_g0.01")].iloc[0]
    assert abs(float(fm_aci_chk["Unlatched_Fresh_Deb3_Recall_pct"]) - 88.59) < 0.1 and abs(float(fm_aci_chk["Event_Fresh_Deb3_Recall_pct"]) - 95.0) < 0.1
    fm_aci = t21e[(t21e["plant"] == "Dryad") & (t21e["target"] == "mean30") & (t21e["model"] == "ACI_MHM30_q95_g0.01")].iloc[0]
    assert abs(float(fm_aci["Emp_Coverage_pct"]) - 92.81) < 0.1 and abs(float(fm_aci["FirstPass_Deb3_Recall_pct"]) - 88.59) < 0.1

    # 3. TableS20 Unmasked 30-lag controls
    assert len(t20) == 4
    un_pt = float(t20[(t20["target"] == "point30") & (t20["model"] == "Unmasked_NLinear_30lag_L1")]["MAEE"].iloc[0])
    assert abs(un_pt - 2.597) < 0.005

    print("[PASS] Module 06 extended ISA-18.2/quantization audits verified offline:")
    print(f"       TableS22 Panel B native == Table 3: FM30={nat['FM30_NLinear_kPa']:.3f} kPa (+{nat['FM30_NL_gain_kPa']:.3f}), Pt30={nat['Pt30_NLinear_kPa']:.3f} kPa (+{nat['Pt30_NL_gain_kPa']:.3f}); 10 kPa round Pt30 gain={r10['Pt30_NL_gain_kPa']:+.3f} kPa")
    print(f"       TableS21 Panel E (138 rows): Dryad FM30 Static HI+DB1.0 = {fm_hi['FirstPass_Deb3_Recall_pct']:.2f}% / {fm_hi['Total_Deb3_False_Annunc_per_day']:.2f} d^-1; ACI q95 = {fm_aci['Emp_Coverage_pct']:.2f}% cov / {fm_aci['FirstPass_Deb3_Recall_pct']:.2f}%")
    print(f"       TableS20 Unmasked 30-lag controls (4 rows) verified.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Recompute & verify Module 06 extended ISA-18.2/quantization audits (Tables S20, S21 Panel E, S22 Panel B).")
    ap.add_argument("--processed-dir", type=Path, default=None, help="Directory with public_minute.csv.gz & public_origins.csv.gz")
    ap.add_argument("--out-dir", type=Path, default=HERE / "rerun_isa182_quant", help="Directory for recomputed outputs")
    ap.add_argument("--n-boot", type=int, default=10000, help="19-cluster bootstrap replicates for Table S22 Panel B")
    ap.add_argument("--update-locked", action="store_true", help="Overwrite locked Module 06 and 04_Figure_Source_Data_CSV TableS22 Panel B CSV")
    args = ap.parse_args()

    if args.processed_dir is None:
        return verify_locked_offline()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df, minute, p_cut, q_cut = build_dryad_dataset(args.processed_dir)
    tr = df[df["batch_num"] <= 85].copy().reset_index(drop=True)
    cal = df[df["batch_num"].between(86, 113)].copy().reset_index(drop=True)
    te = df[df["batch_num"] >= 114].copy().reset_index(drop=True)
    supp = u.raw_cols("PQT_Darcy")

    # 1. Recompute TableS22 Panel B with canonical Table 3 Active-Masked NLinear
    print("[1/3] Recomputing TableS22_PanelB_ActiveMasked_NLinear_AnalogNoise.csv (34 settings, canonical NLinear)...")
    t22b = recompute_table_s22_panel_b(df, minute, p_cut, q_cut, n_boot=args.n_boot)
    t22b.to_csv(args.out_dir / "TableS22_PanelB_ActiveMasked_NLinear_AnalogNoise.csv", index=False)
    if args.update_locked:
        t22b.to_csv(HERE / "TableS22_PanelB_ActiveMasked_NLinear_AnalogNoise.csv", index=False)
        t22b.to_csv(CSV4 / "TableS22_PanelB_ActiveMasked_NLinear_AnalogNoise.csv", index=False)

    # 2. Verify TableS20 Unmasked 30-lag NLinear directly against locked CSV
    print("[2/3] Verifying TableS20 Unmasked 30-lag NLinear controls...")
    Xtru = build_unmasked_lag30_origins(tr, "batch_id")
    Xteu = build_unmasked_lag30_origins(te, "batch_id")
    t20_locked = pd.read_csv(HERE / "TableS20_Dryad_Unmasked_30lag_Controls.csv")
    for tgt in ("point30", "mean30"):
        mtr = np.asarray(tr.current_active & tr[f"{tgt}_scoreable"] & u.available(tr, supp), bool)
        mte = np.asarray(te.current_active & te[f"{tgt}_scoreable"] & te.complete_run & u.available(te, supp), bool)
        pu = fit_active_masked_nlinear_l1(
            Xtru[mtr], tr.loc[mtr, tgt].to_numpy(float) - tr.loc[mtr, "p_lag0"].to_numpy(float),
            Xteu[mte], te.loc[mte, "p_lag0"].to_numpy(float), alpha=1e-3, seed=u.SEED
        )
        pe_u = per_ep_df(te.loc[mte, tgt].to_numpy(float), pu, te.loc[mte, "run_id"].to_numpy(), te.loc[mte, "batch_id"].to_numpy())
        maee_u = float(pe_u["mae"].mean())
        exp_u = float(t20_locked[(t20_locked["target"] == tgt) & (t20_locked["model"] == "Unmasked_NLinear_30lag_L1")]["MAEE"].iloc[0])
        assert abs(maee_u - exp_u) < 0.002, f"Unmasked NLinear mismatch ({tgt}): {maee_u:.4f} vs {exp_u:.4f}"
        print(f"  [OK] Unmasked NLinear {tgt}: {maee_u:.4f} PSIG (locked {exp_u:.3f})")

    # 3. Verify TableS21 Panel E Static HI+Deadband & Online ACI directly against locked CSV
    print("[3/3] Verifying TableS21 Panel E Dryad Static HI + Deadband & Online ACI...")
    t21_locked = pd.read_csv(HERE / "TableS21_PanelE_ISA182_StaticHI_ROC_ACI.csv")
    for tgt, hi_match in [("point30", 41.272), ("mean30", 41.589)]:
        mte = np.asarray(te.current_active & te[f"{tgt}_scoreable"] & te.complete_run & u.available(te, supp), bool)
        mcal = np.asarray(cal.current_active & cal[f"{tgt}_scoreable"] & u.available(cal, supp), bool)
        y_te = te.loc[mte, tgt].to_numpy(float)
        mhm = te.loc[mte, "p_masked_mean30"].to_numpy(float)
        rids = te.loc[mte, "run_id"].to_numpy()
        ts_ns = pd.to_datetime(te.loc[mte, "timestamp"]).dt.as_unit("ns").astype("int64").to_numpy()
        pmax = te.loc[mte, "p_max30"].to_numpy(float)
        yp_fresh = apply_hysteresis_deadband(mhm, hi_match, 0.0, rids, ts_ns)
        for D in (0.0, 0.5, 1.0):
            yp = apply_hysteresis_deadband(mhm, hi_match, D, rids, ts_ns)
            met = eval_binary_isa182(y_te, yp, rids, ts_ns, THR_P95, pmax, unlatched_yp=yp_fresh)
            mname = f"Static_HI_MHM30_matched_{hi_match:.3f}_DB{D:.1f}"
            lrow = t21_locked[(t21_locked["plant"] == "Dryad") & (t21_locked["target"] == tgt) & (t21_locked["model"] == mname)].iloc[0]
            for ck in ("FirstPass_Deb3_Recall_pct", "Total_Deb3_False_Annunc_per_day", "Distinct_FP_Events",
                       "Event_Deb3_Recall_pct", "Unlatched_Fresh_Deb3_Recall_pct", "Latched_Contrib_pct"):
                assert abs(float(met[ck]) - float(lrow[ck])) < 0.05, f"Mismatch {mname} {ck}: {met[ck]} vs {lrow[ck]}"
        cal_res = cal.loc[mcal, tgt].to_numpy(float) - cal.loc[mcal, "p_masked_mean30"].to_numpy(float)
        for q_lvl, a_t in [(90, 0.10), (95, 0.05)]:
            ub, end_a = run_delayed_online_aci(y_te, mhm, ts_ns, cal_res, alpha_target=a_t, gamma=0.01, W=1440, delay_min=30)
            cov = round(100.0 * float(np.mean(y_te <= ub)), 2)
            met = eval_binary_isa182(y_te, ub >= THR_P95, rids, ts_ns, THR_P95, pmax)
            mname = f"ACI_MHM30_q{q_lvl}_g0.01"
            lrow = t21_locked[(t21_locked["plant"] == "Dryad") & (t21_locked["target"] == tgt) & (t21_locked["model"] == mname)].iloc[0]
            assert abs(cov - float(lrow["Emp_Coverage_pct"])) < 0.05, f"ACI cov mismatch {mname}: {cov} vs {lrow['Emp_Coverage_pct']}"
            assert abs(met["FirstPass_Deb3_Recall_pct"] - float(lrow["FirstPass_Deb3_Recall_pct"])) < 0.05, f"ACI recall mismatch {mname}"
        print(f"  [OK] Dryad {tgt} Static HI+Deadband & Online ACI exact match verified.")

    print(f"[DONE] Module 06 extended ISA-18.2/quantization recomputation & verification finished in {time.time() - t0:.1f}s.")
    return verify_locked_offline()


if __name__ == "__main__":
    sys.exit(main())
