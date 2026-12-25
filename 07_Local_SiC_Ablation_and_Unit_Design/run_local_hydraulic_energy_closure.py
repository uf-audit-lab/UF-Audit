# -*- coding: utf-8 -*-
"""
Reproducible Dual-Bound Hydraulic-Energy Closure for Local Tubular SiC Ceramic UF (Table 4).

Computes across all 7 pilot operating regimes:
  1. Uniform theoretical hydraulic pumping SEC = P_mean / (3600 * eta_pump) at eta_pump = 0.60.
  2. Cycle-level net water recovery and total pilot-skid SEC (kWh m-3) calibrated against
     metered 24-h utility benchmarks (Route A: 0.593, Route B: 0.650, Stage C1: 0.668 kWh m-3).
  3. Dual physical Stage C2 bounds separating fixed-frequency parasitic auxiliary draw from
     flow-paced ozone dosing:
       - Upper bound (fixed-speed skid / constant O3 generator as actually operated): 1.10 -> 1.32 -> 1.50 kWh m-3
       - Lower bound (flow-paced O3 scaled proportionally to Q / Q_C1): 0.83 -> 0.92 -> 0.98 kWh m-3

Usage:
    python run_local_hydraulic_energy_closure.py
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent

P_FEED_KW = 0.55      # Post-flocculation centrifugal feed pump
P_BW_W_KW = 2.20      # Backwash water pump (6.0 m3/h)
P_BW_A_KW = 3.00      # Compressed-air blower (300 L/min at 300 kPa)
P_O3_KW = 0.95        # Ozone generator (active in Stage C1 & C2 only; 63.3% of continuous nameplate draw)
Q_BW_M3H = 6.0        # Backwash pump flow rate (m3/h)
ETA_PUMP_HYD = 0.60   # Reference hydraulic wire-to-water efficiency for theoretical pumping SEC

REGIME_SPECS = {
    "Route_A":         {"bw_w_s": 30.0, "bw_a_s": 0.0,  "o3_kw": 0.0,     "metered_rec": 87.5, "metered_sec": 0.593},
    "Route_B":         {"bw_w_s": 30.0, "bw_a_s": 15.0, "o3_kw": 0.0,     "metered_rec": 81.2, "metered_sec": 0.650},  # Table S3: 15s+30s air-water BW active Jul 10-18
    "Cal_F6":          {"bw_w_s": 30.0, "bw_a_s": 15.0, "o3_kw": 0.0,     "metered_rec": None, "metered_sec": None},   # Table S3: 15s+30s air-water BW (Jul 17-18)
    "Stage_C1":        {"bw_w_s": 30.0, "bw_a_s": 30.0, "o3_kw": P_O3_KW, "metered_rec": 91.8, "metered_sec": 0.668},
    "Stage_C2_30s30s": {"bw_w_s": 30.0, "bw_a_s": 30.0, "o3_kw": P_O3_KW, "metered_rec": None, "metered_sec": None},
    "Stage_C2_15s30s": {"bw_w_s": 30.0, "bw_a_s": 15.0, "o3_kw": P_O3_KW, "metered_rec": None, "metered_sec": None},
    "Stage_C2_15s15s": {"bw_w_s": 15.0, "bw_a_s": 15.0, "o3_kw": P_O3_KW, "metered_rec": None, "metered_sec": None},
}


def compute_closure(unit_csv: Path):
    df = pd.read_csv(unit_csv).set_index("regime")
    stats = {}
    for reg, spec in REGIME_SPECS.items():
        r = df.loc[reg]
        med_cyc = 118.0 if reg == "Route_A" else float(r["median_dur_min"])
        q_act = float(r["Q_mean_active_m3h"])
        t_h = med_cyc / 60.0
        v_gross = q_act * t_h
        v_bw_pump = Q_BW_M3H * (spec["bw_w_s"] / 3600.0)
        e_feed = P_FEED_KW * t_h
        e_o3 = spec["o3_kw"] * t_h
        e_bw = P_BW_W_KW * (spec["bw_w_s"] / 3600.0) + P_BW_A_KW * (spec["bw_a_s"] / 3600.0)
        stats[reg] = {
            "tot_h": float(r["total_rows"]) / 60.0,
            "act_h": float(r["active_rows"]) / 60.0,
            "med_cyc_min": med_cyc,
            "q_act": q_act,
            "j_med": float(r["J_med_LMH"]),
            "p_mean": float(r["P_mean_kPa"]),
            "v_gross": v_gross,
            "v_bw_pump": v_bw_pump,
            "e_feed": e_feed,
            "e_o3": e_o3,
            "e_bw": e_bw,
            "e_nom": e_feed + e_o3 + e_bw,
            **spec,
        }

    c1 = stats["Stage_C1"]
    v_drain_c1 = max(0.0, (1.0 - 0.918) * c1["v_gross"] - c1["v_bw_pump"])
    eta_c1 = 0.668 / (c1["e_nom"] / (c1["v_gross"] * 0.918))

    rb = stats["Route_B"]
    v_loss_rb = (1.0 - 0.812) * rb["v_gross"]
    eta_rb = 0.650 / (rb["e_nom"] / (rb["v_gross"] * 0.812))

    rows = []
    for reg in REGIME_SPECS:
        st = stats[reg]
        hyd_sec = st["p_mean"] / (3600.0 * ETA_PUMP_HYD)
        if st["metered_rec"] is not None:
            rec_pct = st["metered_rec"]
            sec_lo = sec_hi = st["metered_sec"]
            basis = "metered_24h"
            band = f"{sec_hi:.3f}"
        elif reg == "Cal_F6":
            rec_pct = 100.0 * (1.0 - v_loss_rb / st["v_gross"])
            v_net = st["v_gross"] * (rec_pct / 100.0)
            sec_pt = (st["e_nom"] * eta_rb) / v_net
            sec_lo = sec_pt * 0.90
            sec_hi = sec_pt * 1.10
            basis = "hydraulic_est_from_RtB"
            band = f"{sec_lo:.3f}–{sec_hi:.3f}"
        else:
            v_loss = st["v_bw_pump"] + v_drain_c1
            rec_pct = 100.0 * (1.0 - v_loss / st["v_gross"])
            v_net = st["v_gross"] * (rec_pct / 100.0)
            sec_hi = (st["e_nom"] * eta_c1) / v_net
            q_ratio = st["q_act"] / c1["q_act"]
            sec_lo = ((st["e_feed"] + st["e_o3"] * q_ratio + st["e_bw"]) * eta_c1) / v_net
            basis = "dual_bound_from_C1"
            band = f"{sec_lo:.2f}–{sec_hi:.2f}"
        rows.append({
            "regime": reg,
            "basis": basis,
            "tot_h": round(st["tot_h"], 1),
            "act_h": round(st["act_h"], 1),
            "med_cyc_min": round(st["med_cyc_min"], 1),
            "Q_act_mean_m3h": round(st["q_act"], 3),
            "J_med_LMH": round(st["j_med"], 1),
            "P_mean_kPa": round(st["p_mean"], 1),
            "V_gross_cyc_m3": round(st["v_gross"], 3),
            "Net_Rec_pct": round(rec_pct, 1),
            "Hydraulic_Pumping_SEC_kWh_m3": round(hyd_sec, 3),
            "SEC_flow_paced_lower_kWh_m3": round(sec_lo, 3),
            "SEC_fixed_skid_upper_kWh_m3": round(sec_hi, 3),
            "SEC_kWh_m3": round(sec_pt if reg == "Cal_F6" else sec_hi, 3),
            "SEC_band_kWh_m3": band,
        })
    return pd.DataFrame(rows), v_drain_c1, eta_c1, v_loss_rb, eta_rb


def main():
    unit_csv = HERE / "local_sic_hydraulic_unit_design.csv"
    locked_csv = HERE / "Table4_StageC2_CalF6_Hydraulic_Energy_Closure.csv"
    out_df, v_drain, eta_c1, v_loss_rb, eta_rb = compute_closure(unit_csv)
    print(f"[Closure Calibration] Stage C1: V_drain={v_drain:.3f} m3/cyc, eta_C1={eta_c1:.3f} | Route B: V_loss={v_loss_rb:.3f} m3/cyc, eta_B={eta_rb:.3f}")
    print(out_df[["regime", "Net_Rec_pct", "Hydraulic_Pumping_SEC_kWh_m3", "SEC_flow_paced_lower_kWh_m3", "SEC_fixed_skid_upper_kWh_m3", "SEC_band_kWh_m3"]].to_string(index=False))

    if locked_csv.exists():
        ref = pd.read_csv(locked_csv)
        for col in ("Net_Rec_pct", "Hydraulic_Pumping_SEC_kWh_m3", "SEC_flow_paced_lower_kWh_m3", "SEC_fixed_skid_upper_kWh_m3"):
            max_diff = (out_df[col].to_numpy(float) - ref[col].to_numpy(float)).__abs__().max()
            assert max_diff <= 0.002, f"Mismatch in {col}: max_diff={max_diff}"
        print("[PASS] Recomputed dual-bound Stage C2 & Cal F6 hydraulic-energy closure matches locked CSV to <=0.002.")


if __name__ == "__main__":
    main()
