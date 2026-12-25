# -*- coding: utf-8 -*-
"""Offline verification CLI for Module 07 (Local SiC ceramic UF uniform Delta-P L1,
causal t_active, within-stage R2 consistency, monotone October threshold reliability,
Masked-HMean, local A->B->C censoring, LB01-LB07 inventory, and hydraulic unit design)."""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
CSV4 = HERE.parent / "04_Figure_Source_Data_CSV"
sys.path.insert(0, str(HERE.parent / "06_Dryad_Shift_Equivariant_and_Weight_Ablation"))
import uf_audit_forecast_utils as u  # Verify relative standalone utils import!


def main() -> int:
    ab = pd.read_csv(HERE / "local_sic_uniform_ablation.csv")
    r2 = pd.read_csv(HERE / "local_within_stage_r2_check.csv")
    al = pd.read_csv(HERE / "local_sic_october_alarms.csv")
    mh = pd.read_csv(HERE / "local_masked_hmean_audit.csv")
    abc = pd.read_csv(HERE / "local_sic_abc_ml_check.csv")
    hd = pd.read_csv(HERE / "local_sic_hydraulic_unit_design.csv")
    blk = pd.read_csv(HERE / "local_blocks_inventory.csv")
    wf = pd.read_csv(HERE / "local_representative_waveforms_6h.csv")

    # 1. Exact agreement with 04_Figure_Source_Data_CSV
    assert ab.equals(pd.read_csv(CSV4 / "Local_SiC_Uniform_DeltaL1_Ablation.csv")), "Local ablation CSV mismatch"
    assert al.equals(pd.read_csv(CSV4 / "Local_SiC_October_Threshold_Reliability.csv")), "Local threshold CSV mismatch"
    assert hd.equals(pd.read_csv(CSV4 / "Figure7d_Local_SiC_Unit_Design_Tradeoff.csv")), "Figure7d CSV mismatch"
    assert wf.equals(pd.read_csv(CSV4 / "Figure1a_Local_Representative_Waveforms_6h.csv")), "Figure1a CSV mismatch"

    # 2. Cross-file consistency between local_within_stage_r2_check.csv and local_sic_uniform_ablation.csv (ALL models incl. Causal RLS!)
    for tgt in ["point30", "mean30"]:
        ab_t = ab[ab["target"] == tgt].set_index("model")
        r2_p = r2[(r2["target"] == tgt) & (r2["slice"] == "Pooled_Oct")].set_index("model")
        for mn in r2_p.index:
            assert abs(float(r2_p.loc[mn, "MAEE"]) - float(ab_t.loc[mn, "MAEE_kPa"])) < 0.02, f"Cross-file MAEE mismatch {tgt}/{mn}"
            assert abs(float(r2_p.loc[mn, "RO2"]) - float(ab_t.loc[mn, "RO2"])) < 1e-3, f"Cross-file RO2 mismatch {tgt}/{mn}"

    # 3. Monotone 3-min debouncing & FirstPass columns across ALL 78 local alarm rows
    assert len(al) == 78 and (al["model"] == "Masked_HMean30").sum() == 6 and "FirstPass_Recall_pct" in al.columns
    assert (al["Deb3_Chatter_pct"] <= al["Chatter_pct"]).all(), "Local Deb3 monotonicity violated!"
    assert len(blk) == 7 and int(blk["n_min"].sum()) == 25998

    # 4. Causal Masked-HMean eliminates local Dev Point30 rank flip
    dev_pt = mh[(mh["slice"] == "Local_Dev_JunJul") & (mh["target"] == "point30")].set_index("method")
    assert dev_pt.loc["Masked_HMean10", "MAEE_kPa"] < dev_pt.loc["Persistence", "MAEE_kPa"]
    assert dev_pt.loc["Masked_HMean10", "MAEO_kPa"] < dev_pt.loc["HMean10", "MAEO_kPa"]

    # 5. Local FMean30: XGB-P + t_active & Causal RLS beat Persistence; within-stage RO2 flips positive
    fm = ab[ab["target"] == "mean30"].set_index("model")
    assert fm.loc["XGB_P_tActive_DeltaL1_uniform", "MAEE_kPa"] < fm.loc["Persistence", "MAEE_kPa"] - 2.0
    assert fm.loc["Causal_RLS_P_RPQ_Delta", "MAEE_kPa"] < fm.loc["Persistence", "MAEE_kPa"] - 0.5
    r2_fm = r2[r2["target"] == "mean30"]
    c1_p = r2_fm[(r2_fm["model"] == "Persistence") & (r2_fm["slice"] == "Stage_C1")]["RO2"].iloc[0]
    c2_p = r2_fm[(r2_fm["model"] == "Persistence") & (r2_fm["slice"] == "Stage_C2")]["RO2"].iloc[0]
    c1_t = r2_fm[(r2_fm["model"] == "XGB_P_tActive_DeltaL1_uniform") & (r2_fm["slice"] == "Stage_C1")]["RO2"].iloc[0]
    c2_t = r2_fm[(r2_fm["model"] == "XGB_P_tActive_DeltaL1_uniform") & (r2_fm["slice"] == "Stage_C2")]["RO2"].iloc[0]
    assert c1_p < 0 and c2_p < 0 and c1_t > 0 and c2_t > 0

    # 6. Stage C2 stepped-backwash & A->B->C ML censoring
    hd_idx = hd.set_index("regime")
    assert (hd_idx.loc["Stage_C2_15s15s", "J_med_LMH"] - hd_idx.loc["Stage_C2_30s30s", "J_med_LMH"]) / hd_idx.loc["Stage_C2_30s30s", "J_med_LMH"] < -0.25
    assert len(abc) == 5 and abc.set_index("model").loc["Persistence", "C_minus_A_pct"] < -50.0

    print("[PASS] Module 07 Local SiC ablation, RLS cross-file R2 consistency, monotone Deb3, First-Passage & hydraulic design verified!")


    mod_dir = Path(__file__).resolve().parent
    hyd_c = pd.read_csv(mod_dir / "Table4_StageC2_CalF6_Hydraulic_Energy_Closure.csv")
    assert len(hyd_c) == 7 and "Hydraulic_Pumping_SEC_kWh_m3" in hyd_c.columns and "SEC_flow_paced_lower_kWh_m3" in hyd_c.columns
    c2_15 = hyd_c[hyd_c["regime"] == "Stage_C2_15s15s"].iloc[0]
    assert abs(float(c2_15["Net_Rec_pct"]) - 89.7) < 0.2 and abs(float(c2_15["SEC_fixed_skid_upper_kWh_m3"]) - 1.503) < 0.01
    assert abs(float(c2_15["SEC_flow_paced_lower_kWh_m3"]) - 0.982) < 0.01
    seq_l = pd.read_csv(mod_dir / "Table3_Sequence_StateSpace_Baselines.csv")
    rob_l = pd.read_csv(mod_dir / "TableS18_MainModel_Robustness.csv")
    for _tgt in ("point30", "mean30"):
        _k3 = float(seq_l[(seq_l["plant"] == "Local_SiC") & (seq_l["target"] == _tgt) & (seq_l["model"] == "Damped_Kalman_SS")]["MAEE"].iloc[0])
        _k18 = float(rob_l[(rob_l["plant"] == "Local_SiC_Oct") & (rob_l["target"] == _tgt) & (rob_l["model"] == "Damped_Kalman")]["full_MAEE"].iloc[0])
        assert abs(_k3 - _k18) < 1e-6, f"Table3 vs TableS18 Local Kalman mismatch ({_tgt}): {_k3} != {_k18}"
    print("[PASS] Module 07 extended dual-bound Stage C2, Cal F6 closure & Table3==TableS18 Kalman cross-check verified!")

    # Verify net hydraulic+BW energy breakdown and Stage C2 8/8/7 cycle-by-cycle resistance slopes
    import run_local_net_energy_and_cycle_slopes as ext07
    sys.argv = [sys.argv[0]]
    rc_ext = ext07.main()
    assert rc_ext == 0, "Module 07 net energy & cycle slopes offline verification failed"
    return 0


if __name__ == "__main__":
    sys.exit(main())
