# -*- coding: utf-8 -*-
"""Standalone Active-Masked 30-Lag GRU (16-unit, uniform L1) benchmark on 100% full Dryad SWRO-UF support.

Architecture & protocol:
  - Single-layer gated recurrent unit (H = 16 hidden units, 881 parameters) trained via full 30-step BPTT
    with Adam (cosine LR decay, grad-norm clip 5.0, L2 weight decay 1e-4) under uniform L1 loss (MAE).
  - Input sequence: chronological 30-step causal active-masked shift-differenced lags P(t-30)-P(t) .. P(t-1)-P(t)
    (zero across inactive/backwash troughs), 100% identical support to Active-Masked 30-Lag NLinear
    (147,561 Point30 / 147,560 FMean30 train origins; 59,085 complete / 82,899 all-active test origins).
  - Default mode (or --verify-locked): offline verification of locked Table3 & TableS18 GRU rows (<1 s, zero raw data).
  - Full retraining mode (--recompute --processed-dryad-dir <DIR>): end-to-end 3-seed retraining using Numba @njit
    (with pure-NumPy fallback if Numba is unavailable).
"""
from __future__ import annotations

import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CSV4 = HERE.parent / "04_Figure_Source_Data_CSV"
PSIG_TO_KPA = 6.894757293168361
SEED = 20261104

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):  # Pure-Python fallback decorator when numba is not installed
        def _wrap(fn):
            return fn
        return _wrap


@njit(fastmath=True)
def _gru_batch_step(
    X_batch, y_batch,
    wz, wr, wh, Uz, Ur, Uh, bz, br, bh, vo, bo,
    g_wz, g_wr, g_wh, g_Uz, g_Ur, g_Uh, g_bz, g_br, g_bh, g_vo,
):
    """Exact 30-step forward + full BPTT gradient accumulation under uniform L1 loss for a mini-batch."""
    B, T = X_batch.shape
    H = wz.shape[0]
    g_wz[:] = 0.0; g_wr[:] = 0.0; g_wh[:] = 0.0
    g_Uz[:, :] = 0.0; g_Ur[:, :] = 0.0; g_Uh[:, :] = 0.0
    g_bz[:] = 0.0; g_br[:] = 0.0; g_bh[:] = 0.0
    g_vo[:] = 0.0
    g_bo = 0.0
    loss_sum = 0.0

    h_hist = np.zeros((T + 1, H), dtype=np.float64)
    z_hist = np.zeros((T, H), dtype=np.float64)
    r_hist = np.zeros((T, H), dtype=np.float64)
    n_hist = np.zeros((T, H), dtype=np.float64)
    rh_hist = np.zeros((T, H), dtype=np.float64)

    dh = np.zeros(H, dtype=np.float64)
    dh_prev = np.zeros(H, dtype=np.float64)
    dz_pre = np.zeros(H, dtype=np.float64)
    dr_pre = np.zeros(H, dtype=np.float64)
    dn_pre = np.zeros(H, dtype=np.float64)

    inv_B = 1.0 / B
    for b in range(B):
        h_hist[0, :] = 0.0
        for t in range(T):
            xt = X_batch[b, t]
            for j in range(H):
                az = wz[j] * xt + bz[j]
                ar = wr[j] * xt + br[j]
                for k in range(H):
                    hk = h_hist[t, k]
                    az += Uz[j, k] * hk
                    ar += Ur[j, k] * hk
                zv = 1.0 / (1.0 + np.exp(-az)) if az >= 0.0 else np.exp(az) / (1.0 + np.exp(az))
                rv = 1.0 / (1.0 + np.exp(-ar)) if ar >= 0.0 else np.exp(ar) / (1.0 + np.exp(ar))
                z_hist[t, j] = zv
                r_hist[t, j] = rv
                rh_hist[t, j] = rv * h_hist[t, j]
            for j in range(H):
                an = wh[j] * xt + bh[j]
                for k in range(H):
                    an += Uh[j, k] * rh_hist[t, k]
                nv = np.tanh(an)
                n_hist[t, j] = nv
                zv = z_hist[t, j]
                h_hist[t + 1, j] = (1.0 - zv) * h_hist[t, j] + zv * nv

        pred = bo
        for j in range(H):
            pred += vo[j] * h_hist[T, j]
        diff = pred - y_batch[b]
        loss_sum += abs(diff)
        if diff > 1e-4:
            d_out = inv_B
        elif diff < -1e-4:
            d_out = -inv_B
        else:
            d_out = (diff / 1e-4) * inv_B

        g_bo += d_out
        for j in range(H):
            g_vo[j] += d_out * h_hist[T, j]
            dh[j] = d_out * vo[j]

        for t in range(T - 1, -1, -1):
            xt = X_batch[b, t]
            for j in range(H):
                zv = z_hist[t, j]
                nv = n_hist[t, j]
                hp = h_hist[t, j]
                dhj = dh[j]
                dn = dhj * zv
                dn_pre[j] = dn * (1.0 - nv * nv)
                dz = dhj * (nv - hp)
                dz_pre[j] = dz * zv * (1.0 - zv)
                dh_prev[j] = dhj * (1.0 - zv)

            for k in range(H):
                acc_rh = 0.0
                for j in range(H):
                    acc_rh += Uh[j, k] * dn_pre[j]
                rk = r_hist[t, k]
                hk = h_hist[t, k]
                dh_prev[k] += acc_rh * rk
                dr = acc_rh * hk
                dr_pre[k] = dr * rk * (1.0 - rk)

            for k in range(H):
                acc_z = 0.0
                acc_r = 0.0
                for j in range(H):
                    acc_z += Uz[j, k] * dz_pre[j]
                    acc_r += Ur[j, k] * dr_pre[j]
                dh_prev[k] += acc_z + acc_r

            for j in range(H):
                dzj = dz_pre[j]
                drj = dr_pre[j]
                dnj = dn_pre[j]
                g_wz[j] += dzj * xt
                g_wr[j] += drj * xt
                g_wh[j] += dnj * xt
                g_bz[j] += dzj
                g_br[j] += drj
                g_bh[j] += dnj
                for k in range(H):
                    hk = h_hist[t, k]
                    g_Uz[j, k] += dzj * hk
                    g_Ur[j, k] += drj * hk
                    g_Uh[j, k] += dnj * rh_hist[t, k]

            for j in range(H):
                dh[j] = dh_prev[j]

    return loss_sum * inv_B, g_bo


@njit(fastmath=True)
def _gru_predict(X, wz, wr, wh, Uz, Ur, Uh, bz, br, bh, vo, bo):
    N, T = X.shape
    H = wz.shape[0]
    out = np.empty(N, dtype=np.float64)
    h = np.zeros(H, dtype=np.float64)
    h_new = np.zeros(H, dtype=np.float64)
    z_vec = np.zeros(H, dtype=np.float64)
    rh = np.zeros(H, dtype=np.float64)
    for i in range(N):
        for j in range(H):
            h[j] = 0.0
        for t in range(T):
            xt = X[i, t]
            for j in range(H):
                az = wz[j] * xt + bz[j]
                ar = wr[j] * xt + br[j]
                for k in range(H):
                    hk = h[k]
                    az += Uz[j, k] * hk
                    ar += Ur[j, k] * hk
                zv = 1.0 / (1.0 + np.exp(-az)) if az >= 0.0 else np.exp(az) / (1.0 + np.exp(az))
                rv = 1.0 / (1.0 + np.exp(-ar)) if ar >= 0.0 else np.exp(ar) / (1.0 + np.exp(ar))
                z_vec[j] = zv
                rh[j] = rv * h[j]
            for j in range(H):
                an = wh[j] * xt + bh[j]
                for k in range(H):
                    an += Uh[j, k] * rh[k]
                nv = np.tanh(an)
                zv = z_vec[j]
                h_new[j] = (1.0 - zv) * h[j] + zv * nv
            for j in range(H):
                h[j] = h_new[j]
        pred = bo
        for j in range(H):
            pred += vo[j] * h[j]
        out[i] = pred
    return out


def fit_active_masked_gru_l1(
    X_tr: np.ndarray, y_tr: np.ndarray, X_ev: np.ndarray, p_ev: np.ndarray,
    H: int = 16, epochs: int = 16, batch_size: int = 256, lr0: float = 3e-3, wd: float = 1e-4, seed: int = SEED,
) -> np.ndarray:
    """Fit chronological 30-step Active-Masked GRU via Adam under uniform L1 loss and return P(t) + ΔP_hat."""
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler()
    Z_tr = np.ascontiguousarray(sc.fit_transform(X_tr)[:, ::-1], dtype=np.float64)
    Z_ev = np.ascontiguousarray(sc.transform(X_ev)[:, ::-1], dtype=np.float64)
    y_f = np.ascontiguousarray(y_tr, dtype=np.float64)

    rng = np.random.default_rng(seed)
    wz = rng.normal(0.0, 1.0 / np.sqrt(H), H)
    wr = rng.normal(0.0, 1.0 / np.sqrt(H), H)
    wh = rng.normal(0.0, 1.0 / np.sqrt(H), H)
    Uz = rng.normal(0.0, 0.5 / np.sqrt(H), (H, H))
    Ur = rng.normal(0.0, 0.5 / np.sqrt(H), (H, H))
    Uh = rng.normal(0.0, 0.5 / np.sqrt(H), (H, H))
    bz = np.zeros(H); br = np.zeros(H); bh = np.zeros(H)
    vo = rng.normal(0.0, 0.2 / np.sqrt(H), H)
    bo = float(np.median(y_f))

    params = [wz, wr, wh, Uz, Ur, Uh, bz, br, bh, vo]
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    m_bo, v_bo = 0.0, 0.0
    grads = [np.zeros_like(p) for p in params]
    g_wz, g_wr, g_wh, g_Uz, g_Ur, g_Uh, g_bz, g_br, g_bh, g_vo = grads

    N = len(Z_tr)
    step = 0
    b1, b2, eps = 0.9, 0.999, 1e-8
    for ep in range(epochs):
        perm = rng.permutation(N)
        lr = lr0 * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * ep / epochs)))
        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            if len(idx) < 32:
                continue
            _, g_bo = _gru_batch_step(
                np.ascontiguousarray(Z_tr[idx]), np.ascontiguousarray(y_f[idx]),
                wz, wr, wh, Uz, Ur, Uh, bz, br, bh, vo, bo,
                g_wz, g_wr, g_wh, g_Uz, g_Ur, g_Uh, g_bz, g_br, g_bh, g_vo,
            )
            step += 1
            bc1 = 1.0 - b1 ** step
            bc2 = 1.0 - b2 ** step
            gn2 = g_bo * g_bo + sum(float(np.sum(g * g)) for g in grads)
            clip = 5.0 / np.sqrt(gn2) if gn2 > 25.0 else 1.0
            for pi_idx, (p_arr, g_arr) in enumerate(zip(params, grads)):
                g_c = g_arr * clip + (wd * p_arr if pi_idx in (0, 1, 2, 3, 4, 5, 9) else 0.0)
                m_adam[pi_idx] = b1 * m_adam[pi_idx] + (1.0 - b1) * g_c
                v_adam[pi_idx] = b2 * v_adam[pi_idx] + (1.0 - b2) * (g_c * g_c)
                p_arr -= lr * (m_adam[pi_idx] / bc1) / (np.sqrt(v_adam[pi_idx] / bc2) + eps)
            gb_c = g_bo * clip
            m_bo = b1 * m_bo + (1.0 - b1) * gb_c
            v_bo = b2 * v_bo + (1.0 - b2) * (gb_c * gb_c)
            bo -= lr * (m_bo / bc1) / (np.sqrt(v_bo / bc2) + eps)

    return p_ev + _gru_predict(Z_ev, wz, wr, wh, Uz, Ur, Uh, bz, br, bh, vo, bo)


def verify_locked_offline() -> int:
    t3 = pd.read_csv(HERE / "Table3_Sequence_StateSpace_Baselines.csv")
    t18 = pd.read_csv(HERE / "TableS18_MainModel_Robustness.csv")
    assert t3.equals(pd.read_csv(CSV4 / "Table3_Sequence_StateSpace_Baselines.csv")), "Table3 CSV mismatch vs Module 04"
    assert t18.equals(pd.read_csv(CSV4 / "TableS18_MainModel_Robustness.csv")), "TableS18 CSV mismatch vs Module 04"

    pt = t3[(t3["plant"] == "Dryad") & (t3["target"] == "point30") & (t3["model"] == "ActiveMasked_GRU_30lag_L1")].iloc[0]
    fm = t3[(t3["plant"] == "Dryad") & (t3["target"] == "mean30") & (t3["model"] == "ActiveMasked_GRU_30lag_L1")].iloc[0]
    nl_pt = t3[(t3["plant"] == "Dryad") & (t3["target"] == "point30") & (t3["model"] == "ActiveMasked_NLinear_L1")].iloc[0]
    nl_fm = t3[(t3["plant"] == "Dryad") & (t3["target"] == "mean30") & (t3["model"] == "ActiveMasked_NLinear_L1")].iloc[0]

    assert abs(float(pt["MAEE"]) - 2.606) < 1e-3 and float(pt["MAEE"]) > float(nl_pt["MAEE"])
    assert abs(float(fm["MAEE"]) - 1.352) < 1e-3 and float(fm["MAEE"]) > float(nl_fm["MAEE"])

    r_pt = t18[(t18["plant"] == "Dryad_SWRO_UF") & (t18["target"] == "point30") & (t18["model"] == "ActiveMasked_GRU_30lag_L1")].iloc[0]
    r_fm = t18[(t18["plant"] == "Dryad_SWRO_UF") & (t18["target"] == "mean30") & (t18["model"] == "ActiveMasked_GRU_30lag_L1")].iloc[0]
    assert abs(float(r_pt["full_MAEE"]) - float(pt["MAEE"])) < 1e-6
    assert abs(float(r_fm["full_MAEE"]) - float(fm["MAEE"])) < 1e-6

    mp_csv = "TableS20_Dryad_MaskPreserving_GRU_and_Control_Alarms.csv"
    mp = pd.read_csv(HERE / mp_csv)
    assert mp.equals(pd.read_csv(CSV4 / mp_csv)), "Mask-preserving GRU & control alarms CSV mismatch vs Module 04"
    g2_pt = mp[(mp["panel"] == "GRU_2ch_MaskPreserving_CalES") & (mp["target"] == "point30")].iloc[0]
    g2_fm = mp[(mp["panel"] == "GRU_2ch_MaskPreserving_CalES") & (mp["target"] == "mean30")].iloc[0]
    assert abs(float(g2_pt["MAEE"]) - 2.605) < 1e-3 and float(g2_pt["MAEE"]) > float(nl_pt["MAEE"])
    assert abs(float(g2_fm["MAEE"]) - 1.270) < 1e-3 and float(g2_fm["MAEE"]) >= float(nl_fm["MAEE"])
    assert len(mp[mp["panel"] == "ActiveMasked_Controls_Alarm"]) == 8

    print("[PASS] Module 06 Active-Masked 30-Lag GRU (1-ch H=16 & 2-ch mask-preserving H=32 Cal-ES) & control alarms verified!")
    print(f"       Dryad 2-ch Mask-Preserving GRU (H=32, 3393p): Pt30={g2_pt['MAEE']:.3f}, FM30={g2_fm['MAEE']:.3f} vs 31p NLinear={nl_pt['MAEE']:.3f}/{nl_fm['MAEE']:.3f}")
    print(f"       Dryad Point30: GRU={pt['MAEE']:.3f} PSIG ({pt['MAEE']*PSIG_TO_KPA:.2f} kPa) vs NLinear={nl_pt['MAEE']:.3f}")
    print(f"       Dryad FMean30: GRU={fm['MAEE']:.3f} PSIG ({fm['MAEE']*PSIG_TO_KPA:.2f} kPa) vs NLinear={nl_fm['MAEE']:.3f}")
    return 0


def recompute_from_dryad(processed_dryad_dir: Path, out_dir: Path) -> int:
    """End-to-end 3-seed GRU retraining on 100% full Dryad SWRO-UF support (requires CC0 Dryad archive)."""
    sys.path.insert(0, str(HERE))
    import uf_audit_forecast_utils as u
    import run_dryad_sequence_conformal_extended as seq_mod

    df = u.load_dryad_processed(processed_dryad_dir)
    tr = df[df.partition == "train"].reset_index(drop=True)
    te = df[df.partition == "test"].reset_index(drop=True)
    supp = u.raw_cols("PQT_Darcy")
    X_tr30 = seq_mod.build_active_masked_lag30(tr, "time_block_id")
    X_te30 = seq_mod.build_active_masked_lag30(te, "time_block_id")

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for target in ("point30", "mean30"):
        m_tr = np.asarray(tr.current_active & tr[f"{target}_scoreable"] & u.available(tr, supp), bool)
        m_te = np.asarray(te.current_active & te[f"{target}_scoreable"] & te.complete_run & u.available(te, supp), bool)
        y_tr_dp = tr.loc[m_tr, target].to_numpy(float) - tr.loc[m_tr, "p_lag0"].to_numpy(float)
        p_ev = te.loc[m_te, "p_lag0"].to_numpy(float)
        y_te = te.loc[m_te, target].to_numpy(float)
        rids = te.loc[m_te, "run_id"].to_numpy()
        bids = te.loc[m_te, "time_block_id"].to_numpy()

        seed_maees = []
        pr_primary = None
        for sd in (SEED, SEED + 1, SEED + 2):
            pr = fit_active_masked_gru_l1(X_tr30[m_tr], y_tr_dp, X_te30[m_te], p_ev, seed=sd)
            mv = u.maee(y_te, pr, rids)
            seed_maees.append(mv)
            if sd == SEED:
                pr_primary = pr
            print(f"  Dryad {target:7s} GRU seed={sd}: MAEE={mv:.4f} PSIG ({mv*PSIG_TO_KPA:.2f} kPa)")
        lo_c, md_c, hi_c = seq_mod.leave_one_group_maee(y_te, pr_primary, rids, bids)
        rows.append({
            "plant": "Dryad", "target": target, "model": "ActiveMasked_GRU_30lag_L1",
            "MAEE": round(seed_maees[0], 3), "seed3_mean": round(float(np.mean(seed_maees)), 3),
            "seed3_sd": round(float(np.std(seed_maees, ddof=1)), 3),
            "LOC_min": round(lo_c, 3), "LOC_med": round(md_c, 3), "LOC_max": round(hi_c, 3),
        })
    pd.DataFrame(rows).to_csv(out_dir / "recomputed_dryad_active_masked_gru.csv", index=False)
    print(f"[DONE] Saved recomputed GRU metrics to {out_dir / 'recomputed_dryad_active_masked_gru.csv'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Active-Masked 30-Lag GRU (H=16, L1) Dryad verification & retraining.")
    ap.add_argument("--verify-locked", action="store_true", help="Offline audit of locked Table3 & TableS18 GRU rows (default).")
    ap.add_argument("--recompute", action="store_true", help="Retrain all 3 locked GRU seeds end-to-end from processed Dryad archive.")
    ap.add_argument("--processed-dryad-dir", type=Path, default=None, help="Directory with processed Dryad CSVs (for --recompute).")
    ap.add_argument("--out-dir", type=Path, default=HERE / "recomputed_gru_out", help="Output directory (for --recompute).")
    args = ap.parse_args()
    if args.recompute:
        if args.processed_dryad_dir is None:
            ap.error("--recompute requires --processed-dryad-dir <DIR>")
        return recompute_from_dryad(args.processed_dryad_dir, args.out_dir)
    return verify_locked_offline()


if __name__ == "__main__":
    sys.exit(main())
