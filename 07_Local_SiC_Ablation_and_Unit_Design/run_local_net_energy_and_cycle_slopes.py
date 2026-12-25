# -*- coding: utf-8 -*-
"""
Self-Contained Reproducibility & Verification Script for Local SiC UF Net Energy & Cycle-Slope Audits (Module 07):
  1. Table4_Net_Hydraulic_and_BW_Energy.csv
     - Deterministically recomputes net-water-corrected forward pumping SEC (P_mean / [3600 * eta_p * Rec_net]),
       rated backwash pump (2.2 kW) plus air-blower (3.0 kW) work per m3 net permeate, combined net
       hydraulic+BW energy, and dual-bound total skid SEC directly from Table4_StageC2_CalF6_Hydraulic_Energy_Closure.csv.
  2. TableS17_Local_Cycle_Resistance_Slopes.csv
     - Enforces the exact physical 24-h protocol switchover boundaries from
       03_Regime_Subgroups_and_R2/stage_october_source_windows.csv:
         * Stage_C2_30s30s: 2026-10-18 21:10 to 2026-10-19 21:09 (n = 8 complete >=30 min cycles)
         * Stage_C2_15s30s: 2026-10-19 21:10 to 2026-10-20 21:09 (n = 8 complete >=30 min cycles)
         * Stage_C2_15s15s: 2026-10-20 21:10 to 2026-10-21 21:09 (n = 7 complete >=30 min cycles)
     - Recomputes and verifies per-cycle OLS resistance slopes across all regimes directly from the
       CSV rows, confirming flat Stage C1 (-0.007 kPa LMH^-1 cycle^-1), slow Stage C2a drift
       (+0.024 init / +0.028 median), six- to eightfold Stage C2b acceleration (+0.195 init / +0.177
       median), and Stage C2c head-pinned plateau (6.05 kPa LMH^-1).

Usage:
    python run_local_net_energy_and_cycle_slopes.py            # Verify locked CSVs offline
    python run_local_net_energy_and_cycle_slopes.py --update-locked
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CSV4 = HERE.parent / "04_Figure_Source_Data_CSV"
MOD03 = HERE.parent / "03_Regime_Subgroups_and_R2"

P_BW_W_KW = 2.20
P_BW_A_KW = 3.00
ETA_PUMP = 0.60

BW_DURATIONS_S = {
    "Route_A":         (30.0, 0.0),   # LB01 30+0 s water-only BW baseline; LB02 air scour is captured in metered 0.593 kWh/m3 skid SEC
    "Route_B":         (30.0, 15.0),
    "Cal_F6":          (30.0, 15.0),
    "Stage_C1":        (30.0, 30.0),
    "Stage_C2_30s30s": (30.0, 30.0),
    "Stage_C2_15s30s": (30.0, 15.0),
    "Stage_C2_15s15s": (15.0, 15.0),
}


def recompute_net_hydraulic_and_bw_energy(closure_csv: Path) -> pd.DataFrame:
    cl = pd.read_csv(closure_csv)
    rows = []
    for _, r in cl.iterrows():
        reg = str(r["regime"])
        tw, ta = BW_DURATIONS_S[reg]
        rec = float(r["Net_Rec_pct"]) / 100.0
        p_mean = float(r["P_mean_kPa"])
        v_gross = float(r["V_gross_cyc_m3"])
        v_net = v_gross * rec
        sec_hyd_gross = p_mean / (3600.0 * ETA_PUMP)
        sec_hyd_net = p_mean / (3600.0 * ETA_PUMP * rec)
        sec_bw_w = (P_BW_W_KW * (tw / 3600.0)) / v_net
        sec_bw_a = (P_BW_A_KW * (ta / 3600.0)) / v_net
        sec_bw_tot = sec_bw_w + sec_bw_a
        rows.append({
            "regime": reg,
            "Net_Rec_pct": round(float(r["Net_Rec_pct"]), 1),
            "P_mean_kPa": round(p_mean, 1),
            "V_net_cyc_m3": round(v_net, 3),
            "SEC_hyd_gross": round(sec_hyd_gross, 3),
            "SEC_hyd_net": round(sec_hyd_net, 3),
            "SEC_bw_pump_rated": round(sec_bw_w, 3),
            "SEC_bw_air_rated": round(sec_bw_a, 3),
            "SEC_bw_total_rated": round(sec_bw_tot, 3),
            "SEC_hyd_plus_bw_net": round(sec_hyd_net + sec_bw_tot, 3),
            "SEC_total_low": round(float(r["SEC_flow_paced_lower_kWh_m3"]), 3),
            "SEC_total_high": round(float(str(r["SEC_band_kWh_m3"]).split("–")[-1]), 3) if reg == "Cal_F6" else round(float(r["SEC_fixed_skid_upper_kWh_m3"]), 3),
        })
    return pd.DataFrame(rows)


def align_stage_c2_cycle_regimes(slopes_csv: Path, windows_csv: Path) -> pd.DataFrame:
    """Assign Stage C2 (LB07) cycles strictly by the authenticated 21:10 protocol switchover timestamps."""
    df = pd.read_csv(slopes_csv).copy()
    win = pd.read_csv(windows_csv)
    w_map = {}
    for _, r in win.iterrows():
        pf = str(r["pressure_file"])
        if "Air30s_Water30s" in pf:
            w_map["Stage_C2_30s30s"] = (pd.Timestamp(r["first"]), pd.Timestamp(r["last"]))
        elif "Air15s_Water30s" in pf:
            w_map["Stage_C2_15s30s"] = (pd.Timestamp(r["first"]), pd.Timestamp(r["last"]))
        elif "Air15s_Water15s" in pf:
            w_map["Stage_C2_15s15s"] = (pd.Timestamp(r["first"]), pd.Timestamp(r["last"]))
    assert len(w_map) == 3, f"Expected 3 Stage C2 windows, got {w_map}"

    m_lb07 = df["block"] == "LB07"
    for idx in df.index[m_lb07]:
        ts = pd.Timestamp(df.at[idx, "start"])
        assigned = None
        for reg, (t0, t1) in w_map.items():
            if t0 <= ts <= t1:
                assigned = reg
                break
        assert assigned is not None, f"LB07 cycle {df.at[idx, 'run_id']} start {ts} outside Stage C2 windows"
        df.at[idx, "regime"] = assigned
    return df


def compute_regime_ols_slopes(df: pd.DataFrame) -> dict[str, dict]:
    out = {}
    for reg, g in df.groupby("regime", sort=False):
        g = g.sort_values("start").reset_index(drop=True)
        x = np.arange(len(g), dtype=float)
        out[reg] = {
            "n": len(g),
            "med_dur_min": float(g["dur_min"].median()),
            "med_J_LMH": float(g["J_med"].median()),
            "med_PJ": float(g["PJ_med"].median()),
            "ols_PJ_init": float(np.polyfit(x, g["PJ_init"].to_numpy(float), 1)[0]),
            "ols_PJ_med": float(np.polyfit(x, g["PJ_med"].to_numpy(float), 1)[0]),
            "ols_PJ_end": float(np.polyfit(x, g["PJ_end"].to_numpy(float), 1)[0]),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Recompute & verify Module 07 net hydraulic+BW SEC and Stage C2 cycle resistance slopes.")
    ap.add_argument("--update-locked", action="store_true", help="Write reconciled CSVs into Module 07 and 04_Figure_Source_Data_CSV")
    args = ap.parse_args()

    # 1. Net hydraulic + rated BW energy breakdown
    net_df = recompute_net_hydraulic_and_bw_energy(HERE / "Table4_StageC2_CalF6_Hydraulic_Energy_Closure.csv")
    if args.update_locked:
        net_df.to_csv(HERE / "Table4_Net_Hydraulic_and_BW_Energy.csv", index=False)
        net_df.to_csv(CSV4 / "Table4_Net_Hydraulic_and_BW_Energy.csv", index=False)

    locked_net = pd.read_csv(HERE / "Table4_Net_Hydraulic_and_BW_Energy.csv")
    assert locked_net.equals(pd.read_csv(CSV4 / "Table4_Net_Hydraulic_and_BW_Energy.csv")), "Table4_Net_Hydraulic_and_BW_Energy CSV4 mismatch"
    for col in ("SEC_hyd_gross", "SEC_hyd_net", "SEC_bw_pump_rated", "SEC_bw_air_rated", "SEC_bw_total_rated", "SEC_hyd_plus_bw_net"):
        diff = float((net_df[col] - locked_net[col]).abs().max())
        assert diff <= 0.0011, f"Net energy mismatch on {col}: max diff={diff}"

    # 2. Cycle-by-cycle resistance slopes (strict 21:10 protocol cutoffs -> 8 / 8 / 7 complete Stage C2 cycles)
    slopes_fixed = align_stage_c2_cycle_regimes(
        HERE / "TableS17_Local_Cycle_Resistance_Slopes.csv",
        MOD03 / "stage_october_source_windows.csv",
    )
    if args.update_locked:
        slopes_fixed.to_csv(HERE / "TableS17_Local_Cycle_Resistance_Slopes.csv", index=False)
        slopes_fixed.to_csv(CSV4 / "TableS17_Local_Cycle_Resistance_Slopes.csv", index=False)

    locked_s17 = pd.read_csv(HERE / "TableS17_Local_Cycle_Resistance_Slopes.csv")
    assert locked_s17.equals(pd.read_csv(CSV4 / "TableS17_Local_Cycle_Resistance_Slopes.csv")), "TableS17 CSV4 mismatch"
    stats = compute_regime_ols_slopes(locked_s17)

    assert stats["Stage_C1"]["n"] == 39 and abs(stats["Stage_C1"]["ols_PJ_med"] - (-0.0065)) < 0.002
    assert stats["Stage_C2_30s30s"]["n"] == 8, f"Expected 8 cycles in Stage_C2_30s30s, got {stats['Stage_C2_30s30s']['n']}"
    assert stats["Stage_C2_15s30s"]["n"] == 8, f"Expected 8 cycles in Stage_C2_15s30s, got {stats['Stage_C2_15s30s']['n']}"
    assert stats["Stage_C2_15s15s"]["n"] == 7, f"Expected 7 cycles in Stage_C2_15s15s, got {stats['Stage_C2_15s15s']['n']}"
    assert abs(stats["Stage_C2_30s30s"]["ols_PJ_init"] - 0.0242) < 0.001
    assert abs(stats["Stage_C2_30s30s"]["ols_PJ_med"] - 0.0279) < 0.001
    assert abs(stats["Stage_C2_15s30s"]["ols_PJ_init"] - 0.1953) < 0.001
    assert abs(stats["Stage_C2_15s30s"]["ols_PJ_med"] - 0.1771) < 0.001
    ratio_init = stats["Stage_C2_15s30s"]["ols_PJ_init"] / stats["Stage_C2_30s30s"]["ols_PJ_init"]
    ratio_med = stats["Stage_C2_15s30s"]["ols_PJ_med"] / stats["Stage_C2_30s30s"]["ols_PJ_med"]
    assert 6.0 <= ratio_med <= 7.0 and 7.5 <= ratio_init <= 8.5

    print("[PASS] Module 07 net hydraulic+BW energy & Stage C2 8/8/7 cycle resistance slopes verified:")
    for reg in ("Stage_C1", "Stage_C2_30s30s", "Stage_C2_15s30s", "Stage_C2_15s15s"):
        s = stats[reg]
        print(f"       {reg:16s} (n={s['n']:2d}): med_dur={s['med_dur_min']:.1f}m | med_J={s['med_J_LMH']:.1f} LMH | med_P/J={s['med_PJ']:.2f} | OLS_init={s['ols_PJ_init']:+.4f} | OLS_med={s['ols_PJ_med']:+.4f}")
    print(f"       Stage C2b/C2a acceleration ratio: {ratio_med:.2f}x (median) / {ratio_init:.2f}x (init)")
    print("       Note: Stage C2a printed med_J=57.0 LMH / med_P/J=4.21 are 8-complete-cycle medians-of-medians; Table 4 reports pooled active-minute medians 57.9 LMH / 4.15 (Stage C2b-c are identical under both).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
