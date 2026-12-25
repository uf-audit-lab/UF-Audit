"""Pytest-compatible & standalone verification suite for UF-Audit v1.1.0 generic package, strict purge gap, arbitrary --freq, custom plugins, --plot, and dual-process public demos."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "06_Dryad_Shift_Equivariant_and_Weight_Ablation"))

import uf_audit
import uf_audit_forecast_utils as u


def test_strict_regular_grid_alignment_and_arbitrary_freq():
    """Missing steps become NaN (zero interpolation) across 1min and 5min frequencies so horizons never shift across gaps."""
    ts = list(pd.date_range("2026-06-01 00:00:00", periods=40, freq="1min"))
    ts_gapped = ts[:20] + [ts[19]] + [t + pd.Timedelta(minutes=15) for t in ts[20:]]
    p_vals = [100.0 + i for i in range(20)] + [119.5] + [200.0 + i for i in range(20)]
    raw = pd.DataFrame({"timestamp": ts_gapped, "pressure": p_vals, "flow": 1.0})

    aligned, meta = uf_audit.align_to_1min_grid(raw, timestamp_col="timestamp", pressure_col="pressure", flow_col="flow")
    assert meta["timestamp_aligned"] is True
    assert meta["step_seconds"] == 60.0
    assert meta["n_duplicates_dropped"] == 1
    assert meta["n_missing_minutes_inserted"] == 15
    assert len(aligned) == 55
    assert abs(aligned.loc[19, "pressure"] - 119.5) < 1e-9
    assert aligned.loc[20:34, "pressure"].isna().all()

    y_pt, y_fm = uf_audit.compute_horizon_targets(aligned["pressure"].to_numpy(float), horizon=30)
    assert np.isnan(y_pt[0]) and np.isnan(y_fm[0])
    assert abs(y_pt[5] - 200.0) < 1e-9 and np.isnan(y_fm[5])

    # Verify generalized 5-min alignment
    aligned5, meta5 = uf_audit.align_to_regular_grid(raw, timestamp_col="timestamp", pressure_col="pressure", freq="5min")
    assert meta5["step_seconds"] == 300.0 and meta5["n_missing_steps_inserted"] >= 2


def test_reusable_models_plugins_and_eq9_kalman_gain():
    """Verify ActiveMaskedNLinear, DampedKalmanFilter1D (Eq. 9), DeltaPL1XGBoost, LeakyCausalRLS, and CustomForecasterPlugin."""
    phi = 0.80
    expected_pt30 = float(np.sum(phi ** np.arange(1, 31)))
    assert abs(uf_audit.DampedKalmanFilter1D.horizon_multiplier(phi, 30, "point") - expected_pt30) < 1e-12
    assert abs(expected_pt30 - 3.995048) < 1e-4

    rng = np.random.default_rng(20261104)
    n = 600
    t = np.arange(n, dtype=float)
    act = (t % 120) < 110
    p = np.where(act, 30.0 + 0.08 * (t % 120) + rng.normal(0, 0.2, n), 0.5)
    q = np.where(act, 10.0, 0.0)
    t_act = np.where(act, (t % 120) + 1.0, 0.0)
    y_pt, y_fm = uf_audit.compute_horizon_targets(p, horizon=30)
    tr_m = np.arange(n) < 300  # 60-min purge before test >= 360

    nl = uf_audit.ActiveMaskedNLinear(max_lag=30).fit(p, act, y_fm, train_mask=tr_m)
    pr_nl = nl.predict(p, act)
    assert nl.fitted_ and np.isfinite(pr_nl[act]).all() and np.isnan(pr_nl[~act]).all()

    kf = uf_audit.DampedKalmanFilter1D(phi=0.80, q_level=0.05, q_slope=0.001, r_obs=0.5)
    pr_kf = kf.predict(p, act, horizon=30, target="fmean")
    assert np.isfinite(pr_kf[act]).all() and np.isnan(pr_kf[~act]).all()

    xgb = uf_audit.DeltaPL1XGBoost(max_lag=15, n_estimators=40).fit(p, act, y_fm, train_mask=tr_m, t_active=t_act, flow=q)
    pr_xgb = xgb.predict(p, act, t_active=t_act, flow=q)
    assert xgb.fitted_ and np.isfinite(pr_xgb[act]).all() and np.isnan(pr_xgb[~act]).all()

    rls = uf_audit.LeakyCausalRLS()
    pr_rls = rls.predict(p, act, y_fm, horizon=30, flow=q)
    assert np.isfinite(pr_rls[act]).all() and np.nanmax(np.abs(pr_rls[act] - p[act])) < 50.0

    plug = uf_audit.CustomForecasterPlugin(Ridge(alpha=10.0), max_lag=15).fit(p, act, y_fm, train_mask=tr_m)
    pr_plug = plug.predict(p, act)
    assert plug.fitted_ and np.isfinite(pr_plug[act]).all() and np.isnan(pr_plug[~act]).all()


def test_algorithmic_parity_eq12_deadband_and_alarm_bounds():
    """Verify Eq. (12) analytical SNR, physical dip bridging, physically scaled deadband, episode-reset Deb3, and pre-seeded ACI."""
    assert abs(uf_audit.analytical_slope_snr(0.10, 14.098, 0.0) - 345.329) < 0.05
    assert abs(uf_audit.analytical_slope_snr(0.10, 14.098, 4.0) - 2.492) < 0.05
    assert uf_audit.recommend_deadband(0.015, 1.4685) >= 0.70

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


def test_synthetic_purged_audit_plot_plugin_and_module06_helpers():
    """Run full 4-layer audit with purge verification, custom plugin, --plot, and Module 06 recompute helpers."""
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
            t_idx += 7
    syn_df = pd.DataFrame(rows, columns=["timestamp", "pressure", "flow"])

    with tempfile.TemporaryDirectory(prefix="uf_audit_v11_test_") as td:
        tdp = Path(td)
        in_csv = tdp / "external_plant.csv"
        out_dir = tdp / "audit_out"
        syn_df.to_csv(in_csv, index=False)

        summary = uf_audit.audit_plant_csv(
            in_csv, out_dir, pressure_col="pressure", flow_col="flow",
            horizon=30.0, purge_minutes=60.0,
            custom_models={"Ridge10": Ridge(alpha=10.0)}, plot=True,
        )
        assert summary["grid_alignment"]["n_missing_minutes_inserted"] == 7
        assert summary["chronological_split"]["purge_minutes"] == 60.0
        assert summary["chronological_split"]["zero_target_overlap_verified"] is True
        assert summary["chronological_split"]["train_cutoff_row"] + 30 <= summary["chronological_split"]["split_row"]
        assert (out_dir / "uf_audit_diagnostics.png").is_file()

        rk = pd.read_csv(out_dir / "dual_weight_ranking.csv")
        assert set(rk["target"]) == {"Point30", "FMean30"}
        assert {"ActiveMasked_NLinear_30lag", "Damped_Kalman_1D", "DeltaP_L1_XGBoost", "Leaky_Causal_RLS", "Custom_Ridge10"}.issubset(set(rk["model"]))
        pt_rk = rk[rk["target"] == "Point30"].set_index("model")
        assert pt_rk.loc["Masked_HMean30", "MAE_E"] < pt_rk.loc["HMean30", "MAE_E"]
        al = pd.read_csv(out_dir / "isa182_alarm_audit.csv")
        assert len(al) == 8 and (al["Deb3_Chatter_pct"] <= al["Raw_Chatter_pct"] + 1e-9).all()

        # Verify Module 06 recompute helpers
        assert hasattr(u, "maee") and hasattr(u, "load_dryad_processed") and hasattr(u, "load_dryad_archive")
        assert abs(u.maee(np.array([10.0, 20.0, 30.0]), np.array([12.0, 22.0, 36.0]), np.array(["R1", "R1", "R2"])) - 4.0) < 1e-9


def test_bundled_dual_process_demos_dryad_and_anaerobic_dm():
    """Live end-to-end CLI execution on BOTH bundled public demos: Dryad seawater UF (PSIG, 1min) & Anaerobic DM wastewater (cm H2O, 1min & 5min)."""
    demo_uf = ROOT / "examples" / "demo_dryad_uf.csv"
    demo_dm = ROOT / "examples" / "demo_anaerobic_dm.csv"
    assert demo_uf.is_file() and demo_dm.is_file()

    with tempfile.TemporaryDirectory(prefix="uf_audit_dual_demo_") as td:
        # 1. Dryad seawater UF (1min, --plot)
        out_uf = Path(td) / "dryad_out"
        res_uf = subprocess.run(
            [sys.executable, str(ROOT / "uf_audit_cli.py"), "audit",
             "--input", str(demo_uf), "--output-dir", str(out_uf),
             "--pressure-col", "pressure", "--flow-col", "flow", "--horizon", "30", "--plot"],
            capture_output=True, text=True, check=True,
        )
        s_uf = json.loads(res_uf.stdout)
        assert s_uf["chronological_split"]["purge_minutes"] == 60.0
        assert s_uf["chronological_split"]["zero_target_overlap_verified"] is True
        assert s_uf["segmentation"]["n_complete_episodes"] == 32
        assert s_uf["default_deadband_D"] >= 0.70
        assert (out_uf / "uf_audit_diagnostics.png").is_file()

        rk_uf = pd.read_csv(out_uf / "dual_weight_ranking.csv")
        fm_uf = rk_uf[rk_uf["target"] == "FMean30"].set_index("model")
        assert int(fm_uf.loc["ActiveMasked_NLinear_30lag", "n_episodes"]) == 7
        assert int(fm_uf.loc["ActiveMasked_NLinear_30lag", "n_origins"]) == 13185
        assert float(fm_uf.loc["ActiveMasked_NLinear_30lag", "RO2"]) > 0.65
        assert float(fm_uf.loc["ActiveMasked_NLinear_30lag", "MAE_E"]) < float(fm_uf.loc["Masked_HMean30", "MAE_E"])
        assert float(fm_uf.loc["DeltaP_L1_XGBoost", "MAE_E"]) < float(fm_uf.loc["ActiveMasked_NLinear_30lag", "MAE_E"])
        assert float(fm_uf.loc["Leaky_Causal_RLS", "MAE_E"]) < float(fm_uf.loc["Persistence", "MAE_E"])

        al_uf = pd.read_csv(out_uf / "isa182_alarm_audit.csv")
        fm_al = al_uf[al_uf["target"] == "FMean30"].set_index("strategy")
        pt_al = al_uf[al_uf["target"] == "Point30"].set_index("strategy")
        db_key = [k for k in fm_al.index if k.startswith("Static_HI_Deadband_")][0]
        # Verify deadband meaningfully separates from D=0 and enters ANSI/ISA-18.2 Ideal <=1/d zone!
        assert float(fm_al.loc[db_key, "AllDay_False_Annunc_per_day"]) < 1.0
        assert float(fm_al.loc[db_key, "AllDay_False_Annunc_per_day"]) < float(fm_al.loc["Static_Conformal_q95_D0", "AllDay_False_Annunc_per_day"])
        assert float(fm_al.loc["Causal_Online_ACI_q95", "FirstPass_Deb3_Recall_pct"]) > float(fm_al.loc["Static_Conformal_q95_D0", "FirstPass_Deb3_Recall_pct"])
        assert float(fm_al.loc["Causal_Online_ACI_q95", "FAR_pct"]) < 25.0
        assert float(pt_al.loc["Causal_Online_ACI_q95", "FirstPass_Deb3_Recall_pct"]) > 90.0

        # 2. Anaerobic dynamic-membrane wastewater (5min arbitrary frequency + zero-modification cross-process portability!)
        out_dm5 = Path(td) / "dm_5min_out"
        res_dm5 = subprocess.run(
            [sys.executable, str(ROOT / "uf_audit_cli.py"), "audit",
             "--input", str(demo_dm), "--output-dir", str(out_dm5),
             "--pressure-col", "pressure", "--p-cut", "0.0", "--freq", "5min", "--horizon", "30", "--plot"],
            capture_output=True, text=True, check=True,
        )
        s_dm5 = json.loads(res_dm5.stdout)
        assert s_dm5["grid_alignment"]["step_seconds"] == 300.0
        assert s_dm5["chronological_split"]["purge_steps"] == 12
        assert (out_dm5 / "uf_audit_diagnostics.png").is_file()
        rk_dm5 = pd.read_csv(out_dm5 / "dual_weight_ranking.csv")
        fm_dm5 = rk_dm5[rk_dm5["target"] == "FMean30"].set_index("model")
        assert int(fm_dm5.loc["DeltaP_L1_XGBoost", "n_episodes"]) == 10
        assert float(fm_dm5.loc["DeltaP_L1_XGBoost", "RO2"]) > 0.90


def main() -> int:
    test_strict_regular_grid_alignment_and_arbitrary_freq()
    test_reusable_models_plugins_and_eq9_kalman_gain()
    test_algorithmic_parity_eq12_deadband_and_alarm_bounds()
    test_synthetic_purged_audit_plot_plugin_and_module06_helpers()
    test_bundled_dual_process_demos_dryad_and_anaerobic_dm()
    print("[PASS] Package 11: uf_audit v1.1.0 purge, --freq, models/plugins, --plot & dual-process (Dryad UF + Anaerobic DM) CLI verified!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
