"""Pytest-compatible & standalone verification suite for UF-Audit v1.0 generic package, models, gapped alignment, and bundled CC0 demo CSV."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "06_Dryad_Shift_Equivariant_and_Weight_Ablation"))

import uf_audit
import uf_audit_forecast_utils as u


def test_strict_1min_grid_alignment_no_horizon_shift():
    """Missing minutes must become NaN rows (zero forward interpolation) so 30-min horizon never shifts across telemetry gaps."""
    ts = list(pd.date_range("2026-06-01 00:00:00", periods=40, freq="1min"))
    # Insert a 15-minute telemetry gap after minute 19 + 1 duplicate row
    ts_gapped = ts[:20] + [ts[19]] + [t + pd.Timedelta(minutes=15) for t in ts[20:]]
    p_vals = [100.0 + i for i in range(20)] + [119.5] + [200.0 + i for i in range(20)]
    raw = pd.DataFrame({"timestamp": ts_gapped, "pressure": p_vals, "flow": 1.0})

    aligned, meta = uf_audit.align_to_1min_grid(raw, timestamp_col="timestamp", pressure_col="pressure", flow_col="flow")
    assert meta["timestamp_aligned"] is True
    assert meta["n_duplicates_dropped"] == 1
    assert meta["n_missing_minutes_inserted"] == 15
    assert len(aligned) == 55
    # Duplicate kept last observation (119.5) and gap rows 20..34 are strictly NaN
    assert abs(aligned.loc[19, "pressure"] - 119.5) < 1e-9
    assert aligned.loc[20:34, "pressure"].isna().all()

    y_pt, y_fm = uf_audit.compute_horizon_targets(aligned["pressure"].to_numpy(float), horizon=30)
    # Row 0 + 30 min falls INSIDE the 15-min gap (row 30) -> Point30 and FMean30 must BOTH be NaN!
    assert np.isnan(y_pt[0]) and np.isnan(y_fm[0])
    # Row 5 + 30 min = row 35 (200.0) -> Point30 is 200.0, while FMean30 spans the NaN gap so FMean30 is NaN!
    assert abs(y_pt[5] - 200.0) < 1e-9 and np.isnan(y_fm[5])


def test_reusable_models_and_eq9_kalman_gain():
    """Verify ActiveMaskedNLinear and DampedKalmanFilter1D (exact Gardner & McKenzie Eq. 9 multiplier)."""
    phi = 0.80
    expected_pt30 = float(np.sum(phi ** np.arange(1, 31)))
    assert abs(uf_audit.DampedKalmanFilter1D.horizon_multiplier(phi, 30, "point") - expected_pt30) < 1e-12
    assert abs(expected_pt30 - 3.995048) < 1e-4

    rng = np.random.default_rng(20261104)
    n = 600
    t = np.arange(n, dtype=float)
    act = (t % 120) < 110
    p = np.where(act, 30.0 + 0.08 * (t % 120) + rng.normal(0, 0.2, n), 0.5)
    y_pt, y_fm = uf_audit.compute_horizon_targets(p, horizon=30)
    tr_m = np.arange(n) < 360

    nl = uf_audit.ActiveMaskedNLinear(max_lag=30).fit(p, act, y_fm, train_mask=tr_m)
    pr_nl = nl.predict(p, act)
    assert nl.fitted_ and np.isfinite(pr_nl[act]).all() and np.isnan(pr_nl[~act]).all()

    kf = uf_audit.DampedKalmanFilter1D(phi=0.80, q_level=0.05, q_slope=0.001, r_obs=0.5)
    pr_kf = kf.predict(p, act, horizon=30, target="fmean")
    assert np.isfinite(pr_kf[act]).all() and np.isnan(pr_kf[~act]).all()


def test_algorithmic_parity_eq12_and_alarm_bounds():
    """Verify Eq. (12) analytical SNR, physical dip bridging, episode-reset hysteresis/Deb3, and pre-seeded ACI."""
    assert abs(uf_audit.analytical_slope_snr(0.10, 14.098, 0.0) - 345.329) < 0.05
    assert abs(uf_audit.analytical_slope_snr(0.10, 14.098, 4.0) - 2.492) < 0.05

    dip_df = pd.DataFrame({"pressure": [100.0, 100.0, 0.0, 0.0, 100.0]})
    seg_dip, _ = uf_audit.segment_active_episodes(dip_df, p_cut=10.0, max_bridge=2)
    assert seg_dip["t_active"].tolist() == [1.0, 2.0, 0.0, 0.0, 5.0]

    r_ep = np.array(["E1", "E1", "E2", "E2"])
    assert not np.any(uf_audit.monotone_deb3(np.array([True, True, True, True]), run_ids=r_ep))
    assert uf_audit.apply_hysteresis_deadband(
        np.array([105.0, 96.0, 96.0, 96.0]), p_hi=100.0, deadband=10.0, run_ids=r_ep
    ).tolist() == [True, True, False, False]

    u_pre = uf_audit.online_aci_upper_bound(np.zeros(40), np.zeros(40), alpha_target=0.05, delay=30, init_res=np.full(50, 7.5))
    assert abs(u_pre[0] - 7.5) < 1e-9


def test_synthetic_external_csv_and_module06_helpers():
    """Run full 4-layer CLI audit on a synthetic bipolar 10 kPa plant CSV + test Module 06 recompute helpers."""
    rng = np.random.default_rng(20261104)
    rows = []
    t0 = pd.Timestamp("2026-06-01 00:00:00")
    t_idx = 0
    for cyc in range(18):
        dur = 18 if cyc % 3 == 0 else 120
        base = 110.0 + 4.0 * cyc
        for m in range(dur):
            p_true = base + 0.85 * m + rng.normal(0, 1.5)
            p_step = np.floor(p_true / 10.0) * 10.0
            rows.append((t0 + pd.Timedelta(minutes=t_idx), p_step, 1.05))
            t_idx += 1
        for _ in range(5):
            rows.append((t0 + pd.Timedelta(minutes=t_idx), -250.0, 0.0))
            t_idx += 1
        if cyc == 6:
            t_idx += 7  # Real 7-min telemetry gap
    syn_df = pd.DataFrame(rows, columns=["timestamp", "pressure", "flow"])

    with tempfile.TemporaryDirectory(prefix="uf_audit_generic_test_") as td:
        tdp = Path(td)
        in_csv = tdp / "external_plant.csv"
        out_dir = tdp / "audit_out"
        syn_df.to_csv(in_csv, index=False)

        res = subprocess.run(
            [sys.executable, str(ROOT / "uf_audit_cli.py"), "audit",
             "--input", str(in_csv), "--output-dir", str(out_dir),
             "--pressure-col", "pressure", "--flow-col", "flow", "--horizon", "30"],
            capture_output=True, text=True, check=True,
        )
        summary = json.loads(res.stdout)
        assert summary["grid_alignment"]["n_missing_minutes_inserted"] == 7
        assert summary["segmentation"]["n_complete_episodes"] >= 10
        for fname in ("uf_audit_summary.json", "dual_weight_ranking.csv", "abc_censoring_audit.csv", "quantization_snr_audit.csv", "isa182_alarm_audit.csv"):
            assert (out_dir / fname).is_file(), f"Missing output: {fname}"
        rk = pd.read_csv(out_dir / "dual_weight_ranking.csv")
        assert set(rk["target"]) == {"Point30", "FMean30"}
        assert {"ActiveMasked_NLinear_30lag", "Damped_Kalman_1D", "Masked_HMean30"}.issubset(set(rk["model"]))
        pt_rk = rk[rk["target"] == "Point30"].set_index("model")
        assert pt_rk.loc["Masked_HMean30", "MAE_E"] < pt_rk.loc["HMean30", "MAE_E"]
        abc = pd.read_csv(out_dir / "abc_censoring_audit.csv")
        assert set(abc["target"]) == {"Point30", "FMean30"}
        al = pd.read_csv(out_dir / "isa182_alarm_audit.csv")
        assert len(al) == 8 and (al["Deb3_Chatter_pct"] <= al["Raw_Chatter_pct"] + 1e-9).all()

        # Verify Module 06 recompute helpers
        assert hasattr(u, "maee") and hasattr(u, "load_dryad_processed") and hasattr(u, "load_dryad_archive")
        assert abs(u.maee(np.array([10.0, 20.0, 30.0]), np.array([12.0, 22.0, 36.0]), np.array(["R1", "R1", "R2"])) - 4.0) < 1e-9
        pdir = tdp / "dryad_proc"
        pdir.mkdir()
        n_syn = 160
        ts = pd.date_range("2020-01-01", periods=n_syn, freq="1min")
        p_arr = np.where((np.arange(n_syn) % 60) < 50, 30.0 + 0.1 * (np.arange(n_syn) % 60), 0.5)
        q_arr = np.where((np.arange(n_syn) % 60) < 50, 12.0, 0.0)
        pd.DataFrame({
            "partition": ["train"] * n_syn, "batch_id": ["UF005"] * n_syn, "time_block_id": ["B01"] * n_syn,
            "timestamp": ts, "pressure": p_arr, "flow": q_arr, "temperature": 22.0,
            "clock_valid": True, "pq_finite": True, "temperature_valid": True,
        }).to_csv(pdir / "public_minute.csv.gz", index=False, compression="gzip")
        pd.DataFrame({
            "partition": ["train"] * n_syn, "batch_id": ["UF005"] * n_syn, "time_block_id": ["B01"] * n_syn,
            "timestamp": ts, "point30_scoreable": True, "mean30_scoreable": True, "point30": p_arr, "mean30": p_arr,
        }).to_csv(pdir / "public_origins.csv.gz", index=False, compression="gzip")
        loaded = u.load_dryad_archive(pdir)
        assert len(loaded) == n_syn and {"batch_num", "current_active", "p_masked_mean30", "rdarcy_lag0"}.issubset(loaded.columns)


def test_bundled_cc0_demo_dryad_14d_cli():
    """Live end-to-end execution & exact locked metric audit on the bundled 14-day CC0 Dryad demo CSV (Section 2.6)."""
    demo_csv = ROOT / "examples" / "demo_dryad_14d.csv"
    assert demo_csv.is_file(), f"Missing bundled CC0 demo CSV: {demo_csv}"
    with tempfile.TemporaryDirectory(prefix="uf_audit_demo_test_") as td:
        out_dir = Path(td) / "demo_out"
        res = subprocess.run(
            [sys.executable, str(ROOT / "uf_audit_cli.py"), "audit",
             "--input", str(demo_csv), "--output-dir", str(out_dir),
             "--pressure-col", "pressure", "--flow-col", "flow", "--horizon", "30"],
            capture_output=True, text=True, check=True,
        )
        summary = json.loads(res.stdout)
        assert summary["grid_alignment"]["timestamp_aligned"] is True
        assert summary["grid_alignment"]["n_missing_minutes_inserted"] == 9588
        assert summary["segmentation"]["n_complete_episodes"] == 13
        assert summary["dual_weight_rows"] == 14
        assert summary["abc_censoring_rows"] == 10
        assert summary["alarm_strategy_rows"] == 8
        assert summary["quantization"]["native_Pi_q"] < 0.05

        # Exact locked forecasting assertions (matching Section 2.6 verbatim)
        rk = pd.read_csv(out_dir / "dual_weight_ranking.csv")
        for _, grp in rk.groupby("target"):
            assert (grp["n_origins"] == 4204).all()
        pt = rk[rk["target"] == "Point30"].set_index("model")
        fm = rk[rk["target"] == "FMean30"].set_index("model")
        assert abs(float(pt.loc["ActiveMasked_NLinear_30lag", "MAE_E"]) - 0.8224) < 0.002
        assert abs(float(fm.loc["ActiveMasked_NLinear_30lag", "MAE_E"]) - 0.4741) < 0.002
        assert abs(float(fm.loc["Masked_HMean30", "MAE_E"]) - 0.5024) < 0.002
        assert abs(float(fm.loc["Persistence", "MAE_E"]) - 0.6871) < 0.002

        # Exact locked ISA-18.2 / Online ACI alarm assertions (matching Section 2.6 verbatim)
        al = pd.read_csv(out_dir / "isa182_alarm_audit.csv")
        pt_al = al[al["target"] == "Point30"].set_index("strategy")
        assert int(pt_al.loc["Causal_Online_ACI_q95", "FirstPass_Pos"]) == 35
        assert float(pt_al.loc["Unbiased_Masked_HMean30", "FirstPass_Deb3_Recall_pct"]) == 0.0
        assert abs(float(pt_al.loc["Static_Conformal_q95_D0", "FirstPass_Deb3_Recall_pct"]) - 11.43) < 0.05
        assert abs(float(pt_al.loc["Causal_Online_ACI_q95", "FirstPass_Deb3_Recall_pct"]) - 14.29) < 0.05
        assert abs(float(pt_al.loc["Causal_Online_ACI_q95", "MAR_pct"]) - 0.95) < 0.05
        assert abs(float(pt_al.loc["Causal_Online_ACI_q95", "Deb3_Chatter_pct"]) - 0.071) < 0.01
        assert abs(float(pt_al.loc["Causal_Online_ACI_q95", "AllDay_False_Annunc_per_day"]) - 0.341) < 0.01


def main() -> int:
    test_strict_1min_grid_alignment_no_horizon_shift()
    test_reusable_models_and_eq9_kalman_gain()
    test_algorithmic_parity_eq12_and_alarm_bounds()
    test_synthetic_external_csv_and_module06_helpers()
    test_bundled_cc0_demo_dryad_14d_cli()
    print("[PASS] Package 11: uf_audit 1-min alignment, models, gapped CSV, Module 06 helpers & live CC0 demo_dryad_14d CLI verified!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
