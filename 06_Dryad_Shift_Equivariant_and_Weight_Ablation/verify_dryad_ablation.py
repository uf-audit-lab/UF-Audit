# -*- coding: utf-8 -*-
"""Offline verification CLI for Module 06 (sample-matched Dryad SWRO-UF ablation,
fair model families, monotone threshold debouncing, first-passage pre-exceedance
audit, and synthetic PLC quantization curve backing Tables S20-S22 and Figs. 5-6)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
CSV4 = HERE.parent / "04_Figure_Source_Data_CSV"
sys.path.insert(0, str(HERE))
import uf_audit_forecast_utils as u  # Verify standalone self-contained utils import!


def main() -> int:
    ab = pd.read_csv(HERE / "dryad_unconfounded_ablation_59085.csv")
    al = pd.read_csv(HERE / "dryad_early_warning_and_alarms_59085.csv")
    qt = pd.read_csv(HERE / "dryad_synthetic_quantization_curve.csv")
    mh = pd.read_csv(HERE / "dryad_masked_hmean_audit.csv")
    meta = json.loads((HERE / "dryad_master_summary.json").read_text(encoding="utf-8"))

    # 1. Exact agreement with 04_Figure_Source_Data_CSV
    assert ab.equals(pd.read_csv(CSV4 / "Supplementary_TableS20_Dryad_Shift_Equivariant_Weight_Ablation.csv")), "TableS20 CSV mismatch"
    assert al.equals(pd.read_csv(CSV4 / "Supplementary_TableS21_Dryad_Overpressure_Alarm_Reliability.csv")), "TableS21 CSV mismatch"
    assert qt.equals(pd.read_csv(CSV4 / "Figure6ab_Dryad_Synthetic_Quantization_Curve.csv")), "Figure6ab quantization CSV mismatch"
    mh4 = pd.read_csv(CSV4 / "Masked_HMean_CrossPlant_Audit.csv")
    mh4_dry = mh4[mh4["system"] == "Dryad_SWRO_UF"].drop(columns=["system", "unit"]).reset_index(drop=True)
    assert mh4_dry.shape == mh.shape, "Masked_HMean Dryad shape mismatch"

    # 2. Sample-deletion audit & Active-Masked R_Darcy,20 check
    aud = meta["sample_deletion_audit"]
    assert aud["train_full_origins"] == 147561 and aud["train_full_episodes"] == 347
    assert aud["train_old_dropped_episodes"] == 201 and aud["train_old_dropped_origins"] == 3017
    assert aud["train_new_Qeff_origins"] == 147561 and aud["test_new_Qeff_origins"] == 59085
    ci_m = meta["common_intersection_check"]["mean30"]
    assert abs(ci_m["gain_Darcy_over_P"] - (-0.0049)) < 1e-3, f"Unexpected matched Darcy gain: {ci_m}"
    assert "active_masked_rdarcy_check" in meta, "Missing active_masked_rdarcy_check in summary JSON"

    # 3. Sample-matched FMean30 ranking & full 59,085 support
    fm = ab[ab["target"] == "mean30"].set_index("model")
    assert (fm["n_origins"] == 59085).all(), "Not all FMean30 rows on 59,085 support"
    assert fm.loc["XGB_P_DeltaL1_uniform", "MAEE"] < fm.loc["HMean30", "MAEE"]
    assert fm.loc["Masked_HMean30", "MAEE"] < fm.loc["HMean30", "MAEE"]
    assert fm.loc["L1_MLP_5seed_P_RDarcy_Delta", "MAEE"] < fm.loc["HMean30", "MAEE"]
    assert fm.loc["XGB_P_tActive_DeltaL1_uniform", "MAEE"] > fm.loc["HMean30", "MAEE"]

    # 4. Monotone 3-min debouncing & strict First-Passage columns across all 64 alarm rows
    assert len(al) == 64 and "FirstPass_Recall_pct" in al.columns
    assert (al["Deb3_Chatter_pct"] <= al["Chatter_pct"]).all(), "Dryad Deb3 monotonicity violated"
    p95 = al[(al["target"] == "point30") & (al["threshold"] == "Train_P95")].set_index("model")
    assert p95.loc["Masked_HMean30", "Chatter_pct"] * 3.5 < p95.loc["XGB_P_DeltaL1_uniform", "Chatter_pct"]
    assert p95.loc["Masked_HMean30", "FirstPass_Recall_pct"] == 0.0

    # 5. Synthetic quantization curve checks
    r10 = qt[(qt["mode"] == "round") & (qt["delta_kPa"] == 10.0)].iloc[0]
    f10 = qt[(qt["mode"] == "floor") & (qt["delta_kPa"] == 10.0)].iloc[0]
    assert r10["FM30_XGB_P_kPa"] > r10["FM30_HMean30_kPa"]
    assert f10["mean_bias_kPa"] < -4.5 and f10["FM30_XGB_P95_MAR_pct"] > 40.0

    print("[PASS] Module 06 sample-matched Dryad ablation, monotone Deb3, First-Passage check & quantization curve verified!")
    print(f"       FMean30 MAEE (PSIG): XGB-P={fm.loc['XGB_P_DeltaL1_uniform','MAEE']:.3f}, "
          f"L1-MLP={fm.loc['L1_MLP_5seed_P_RDarcy_Delta','MAEE']:.3f}, "
          f"Masked-HMean30={fm.loc['Masked_HMean30','MAEE']:.3f}, HMean30={fm.loc['HMean30','MAEE']:.3f}")


    # Verify extended active-masked sequence/state-space, ISA-18.2 conformal/quantile, quantization & Table S18
    mod_dir = Path(__file__).resolve().parent
    seq = pd.read_csv(mod_dir / "Table3_Sequence_StateSpace_Baselines.csv")
    d_nl_fm = seq[(seq["plant"] == "Dryad") & (seq["target"] == "mean30") & (seq["model"] == "ActiveMasked_NLinear_L1")].iloc[0]
    assert abs(float(d_nl_fm["MAEE"]) - 1.264) < 0.005, f"Dryad ActiveMasked NLinear mismatch: {d_nl_fm['MAEE']}"
    d_x30_fm = seq[(seq["plant"] == "Dryad") & (seq["target"] == "mean30") & (seq["model"] == "XGB_P_ActiveMasked_30lag")].iloc[0]
    assert abs(float(d_x30_fm["MAEE"]) - 1.269) < 0.005, f"Dryad ActiveMasked XGB-P 30-lag mismatch: {d_x30_fm['MAEE']}"
    qc = pd.read_csv(mod_dir / "TableS21_Quantile_Conformal_FirstPassage.csv")
    assert len(qc) >= 70 and "FirstPass_Deb3_Annunc_per_day" in qc.columns
    assert int((qc["Deb3_Chatter_pct"] > qc["Chatter_pct"] + 1e-9).sum()) == 0
    qdf = pd.read_csv(mod_dir / "dryad_synthetic_quantization_curve.csv")
    assert "floor_corr" in set(qdf["mode"]) and "Pi_q" in qdf.columns
    assert str(qdf.loc[qdf["mode"] == "native", "dp30_SNR"].iloc[0]).lower() == "inf"
    rob = pd.read_csv(mod_dir / "TableS18_MainModel_Robustness.csv")
    assert len(rob) == 30
    for _tgt in ("point30", "mean30"):
        _k3 = float(seq[(seq["plant"] == "Dryad") & (seq["target"] == _tgt) & (seq["model"] == "Damped_Kalman_SS")]["MAEE"].iloc[0])
        _k18 = float(rob[(rob["plant"] == "Dryad_SWRO_UF") & (rob["target"] == _tgt) & (rob["model"] == "Damped_Kalman")]["full_MAEE"].iloc[0])
        assert abs(_k3 - _k18) < 1e-6, f"Table3 vs TableS18 Dryad Kalman mismatch ({_tgt}): {_k3} != {_k18}"
    print("[PASS] Module 06 extended checks (Active-Masked NLinear & fair controls, Kalman, ISA-18.2 Conformal/Quantile, +Delta/2 & Pi_q, Table S18) verified!")

    # Verify extended ISA-18.2/ACI, Unmasked 30-lag, and NLinear quantization/analog-noise audits (Tables S20, S21 Panel E, S22 Panel B)
    import run_dryad_isa182_quant_audits as ext06
    rc_ext = ext06.verify_locked_offline()
    assert rc_ext == 0, "Module 06 extended ISA-18.2/quantization offline verification failed"

    import run_dryad_active_masked_gru_30lag as gru06
    assert gru06.verify_locked_offline() == 0, 'Module 06 GRU offline check failed'
    return 0


if __name__ == "__main__":
    sys.exit(main())
