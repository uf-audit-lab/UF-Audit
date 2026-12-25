"""UF-Audit (v1.0) CLI: generic external UF plant auditing (strict 1-min alignment, Point30 & FMean30, lightweight models) + 11/11 verification suites."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

from .protocol import (
    align_to_1min_grid,
    segment_active_episodes,
    compute_horizon_targets,
    unmasked_trailing_mean,
    masked_trailing_mean,
    dual_weight_metrics,
    censoring_abc_audit,
)
from .models import ActiveMaskedNLinear, DampedKalmanFilter1D
from .quantization import quantization_snr_audit
from .alarm import apply_hysteresis_deadband, online_aci_upper_bound, isa182_alarm_audit


def audit_plant_csv(
    input_csv: Path,
    output_dir: Path,
    timestamp_col: str | None = "timestamp",
    pressure_col: str = "pressure",
    flow_col: str | None = None,
    horizon: int = 30,
    train_frac: float = 0.5,
    p_cut: float | None = None,
    q_cut: float | None = None,
    otsu_scale: float = 1.0,
    threshold_quantile: float = 0.95,
    deadband: float | None = None,
) -> dict:
    """Run the full 4-layer UF-Audit pipeline on any external 1-min plant CSV.

    Layer 1: Strict 1-min NaN-preserving grid alignment, 256-bin Otsu or custom segmentation, Point_h & FMean_h targets, A->B->C censoring.
    Layer 2: Zero-parameter baselines + Active-Masked 30-Lag NLinear (L1) + validation-tuned 1D Damped-Trend Kalman Filter.
    Layer 3: Native PLC step estimation, dimensionless Pi_q, and closed-form Eq. (12) quantization SNR sweep.
    Layer 4: ANSI/ISA-18.2 hysteresis deadband, 3-min debouncing, and 30-min delay-resolved Online ACI alarm frontier.
    """
    t0 = time.time()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(input_csv)
    if pressure_col not in raw.columns:
        raise ValueError(f"Column '{pressure_col}' not found in {input_csv} (columns: {list(raw.columns)})")

    # Layer 1: Strict 1-min timestamp grid alignment (inserts NaN on gaps; zero forward interpolation)
    aligned, grid_meta = align_to_1min_grid(
        raw, timestamp_col=timestamp_col, pressure_col=pressure_col, flow_col=flow_col,
    )
    df, seg_meta = segment_active_episodes(
        aligned, pressure_col=pressure_col, flow_col=flow_col,
        p_cut=p_cut, q_cut=q_cut, otsu_scale=otsu_scale,
    )
    p = pd.to_numeric(df[pressure_col], errors="coerce").to_numpy(dtype=float)
    act = df["current_active"].to_numpy(bool)
    comp = df["complete_run"].to_numpy(bool)
    rids = df["run_id"].to_numpy()
    n = len(df)

    # Dual horizon targets: Point_h and FMean_h + identical 31-point contiguous finite history support (Section 2.2)
    y_pt, y_fm = compute_horizon_targets(p, horizon=horizon)
    hist_ok = (pd.Series(np.isfinite(p).astype(int)).rolling(31, min_periods=31).sum().to_numpy() == 31)
    split_row = max(1, min(n - 1, int(round(n * float(train_frac)))))
    tr_row_mask = np.zeros(n, dtype=bool)
    tr_row_mask[:split_row] = True
    te_row_mask = ~tr_row_mask

    # Layer 2: Dual-weighting ranking audit for BOTH Point_h and FMean_h on identical support
    zero_param = {
        "Persistence": p,
        "HMean10": unmasked_trailing_mean(p, 10),
        "HMean30": unmasked_trailing_mean(p, 30),
        "Masked_HMean10": masked_trailing_mean(p, act, 10),
        "Masked_HMean30": masked_trailing_mean(p, act, 30),
    }

    rank_rows = []
    kalman_params = {}
    for tkey, tlabel, y_tgt in [("point", f"Point{horizon}", y_pt), ("fmean", f"FMean{horizon}", y_fm)]:
        m_eval_all = comp & hist_ok & np.isfinite(p) & np.isfinite(y_tgt)
        # Prefer held-out chronological split if it holds >=2 episodes; else fall back to full complete support
        m_eval = m_eval_all & te_row_mask
        m_train = act & np.isfinite(p) & np.isfinite(y_tgt) & tr_row_mask
        split_label = "chronological_holdout"
        if int(m_eval.sum()) < 30 or pd.Series(rids[m_eval]).nunique() < 2:
            m_eval = m_eval_all
            split_label = "full_complete_support"

        # Fit ActiveMaskedNLinear & tune DampedKalmanFilter1D strictly on training/calibration prefix
        nl = ActiveMaskedNLinear(max_lag=min(30, horizon), alpha=1e-3).fit(p, act, y_tgt, train_mask=m_train)
        pr_nl = nl.predict(p, act)

        kf = DampedKalmanFilter1D.tune(
            p, act, y_tgt, rids, cal_mask=(m_eval_all & tr_row_mask), horizon=horizon, target=tkey,
        )
        pr_kf = kf.predict(p, act, horizon=horizon, target=tkey)
        kalman_params[tlabel] = {
            "phi": kf.phi, "q_level": round(kf.q_level, 5),
            "q_slope": round(kf.q_slope, 6), "r_obs": round(kf.r_obs, 4),
        }

        all_models = {
            **zero_param,
            "ActiveMasked_NLinear_30lag": pr_nl,
            "Damped_Kalman_1D": pr_kf,
        }
        t_rows = []
        for mn, pr in all_models.items():
            met = dual_weight_metrics(y_tgt[m_eval], pr[m_eval], rids[m_eval])
            t_rows.append({
                "target": tlabel,
                "eval_split": split_label,
                "model": mn,
                **{k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else v) for k, v in met.items()},
            })
        t_df = pd.DataFrame(t_rows)
        if len(t_df):
            t_df["Rank_MAEE"] = t_df["MAE_E"].rank(method="min").astype(int)
            t_df["Rank_MAEO"] = t_df["MAE_O"].rank(method="min").astype(int)
            rank_rows.append(t_df)

    rank_df = pd.concat(rank_rows, ignore_index=True) if rank_rows else pd.DataFrame()
    rank_df.to_csv(output_dir / "dual_weight_ranking.csv", index=False)

    # Ordered A->B->C censoring leakage audit (both Point_h and FMean_h)
    abc_df = censoring_abc_audit(df, pressure_col=pressure_col, horizon=horizon, targets=("point", "fmean"))
    abc_df.to_csv(output_dir / "abc_censoring_audit.csv", index=False)

    # Layer 3: Sensing resolution & Eq. (12) quantization SNR audit
    q_sum, q_df = quantization_snr_audit(p, act, horizon=horizon)
    q_df.to_csv(output_dir / "quantization_snr_audit.csv", index=False)

    # Layer 4: ANSI/ISA-18.2 hysteresis deadband & delayed Online ACI early-warning audit (Point_h & FMean_h)
    alarm_rows = []
    mhm30 = zero_param["Masked_HMean30"]
    for tlabel, y_tgt in [(f"Point{horizon}", y_pt), (f"FMean{horizon}", y_fm)]:
        m_eval = comp & hist_ok & np.isfinite(p) & np.isfinite(y_tgt)
        eval_idx = np.flatnonzero(m_eval)
        if len(eval_idx) < 200:
            continue
        split = max(50, min(len(eval_idx) - 50, int(round(len(eval_idx) * float(train_frac)))))
        tr_idx, te_idx = eval_idx[:split], eval_idx[split:]
        thr = float(np.nanquantile(p[tr_idx], threshold_quantile))
        cal_res = y_tgt[tr_idx] - mhm30[tr_idx]
        cal_res = cal_res[np.isfinite(cal_res)]
        q95 = float(np.quantile(cal_res, 0.95)) if len(cal_res) else 0.0
        db = float(deadband) if deadband is not None else max(0.0, 0.5 * q_sum.get("native_step_est", 0.0))

        y_te = y_tgt[te_idx]
        p_te = p[te_idx]
        pr_te = mhm30[te_idx]
        rids_te = rids[te_idx]
        u_aci = online_aci_upper_bound(
            y_te, pr_te, alpha_target=0.05, gamma=0.01,
            window=min(720, max(60, len(te_idx) // 3)), delay=horizon, q_init=q95, init_res=cal_res,
        )

        strategies = [
            ("Unbiased_Masked_HMean30", apply_hysteresis_deadband(pr_te, thr, 0.0, run_ids=rids_te)),
            ("Static_Conformal_q95_D0", apply_hysteresis_deadband(pr_te + q95, thr, 0.0, run_ids=rids_te)),
            (f"Static_HI_Deadband_{db:.2f}", apply_hysteresis_deadband(pr_te, thr - q95, db, run_ids=rids_te)),
            ("Causal_Online_ACI_q95", apply_hysteresis_deadband(u_aci, thr, 0.0, run_ids=rids_te)),
        ]
        for sname, raw_a in strategies:
            am = isa182_alarm_audit(y_te, p_te, raw_a, thr=thr, safe_window=horizon, run_ids=rids_te)
            alarm_rows.append({
                "target": tlabel, "strategy": sname,
                "threshold": round(thr, 4), "q95_offset": round(q95, 4), **am,
            })
    alarm_df = pd.DataFrame(alarm_rows)
    alarm_df.to_csv(output_dir / "isa182_alarm_audit.csv", index=False)

    summary = {
        "input_csv": str(input_csv),
        "runtime_sec": round(time.time() - t0, 3),
        "grid_alignment": grid_meta,
        "segmentation": seg_meta,
        "kalman_selected_params": kalman_params,
        "quantization": q_sum,
        "dual_weight_rows": int(len(rank_df)),
        "abc_censoring_rows": int(len(abc_df)),
        "alarm_strategy_rows": int(len(alarm_df)),
    }
    (output_dir / "uf_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _archive_root() -> Path:
    return Path(__file__).resolve().parents[1]


def get_suites(root: Path) -> list[tuple[str, Path, list[str]]]:
    return [
        ("Module 01: Core UF forecasting & 176-file SHA-256 manifest",
         root / "01_UF_Core_Forecasting", [sys.executable, "run.py", "verify"]),
        ("Module 02: Public wastewater controls (DM & bench UF)",
         root / "02_Public_Wastewater_Benchmarks", [sys.executable, "run_extension.py", "all"]),
        ("Module 03: Operational subgroups, pooled R2 & block bootstrap",
         root / "03_Regime_Subgroups_and_R2", [sys.executable, "audit_stage_numbers.py"]),
        ("Module 05: Shift-equivariant Delta-H & L1 positive control",
         root / "05_Shift_Equivariant_Control", [sys.executable, "run_shift_equivariant_control.py"]),
        ("Module 06a: Sample-matched Dryad ablation & Table S20-S22 audit",
         root / "06_Dryad_Shift_Equivariant_and_Weight_Ablation", [sys.executable, "verify_dryad_ablation.py"]),
        ("Module 06b: Active-Masked 30-Lag GRU (1-ch & 2-ch mask-preserving) check",
         root / "06_Dryad_Shift_Equivariant_and_Weight_Ablation", [sys.executable, "run_dryad_active_masked_gru_30lag.py"]),
        ("Module 06c: ANSI/ISA-18.2 deadband, RoC, ACI & analog-noise audit",
         root / "06_Dryad_Shift_Equivariant_and_Weight_Ablation", [sys.executable, "run_dryad_isa182_quant_audits.py"]),
        ("Module 07a: Local SiC ablation, RLS & unit-design verification",
         root / "07_Local_SiC_Ablation_and_Unit_Design", [sys.executable, "verify_local_ablation.py"]),
        ("Module 07b: Dual-bound hydraulic & skid energy closure",
         root / "07_Local_SiC_Ablation_and_Unit_Design", [sys.executable, "run_local_hydraulic_energy_closure.py"]),
        ("Module 07c: Net BW energy & Stage C2 8/8/7 resistance slopes",
         root / "07_Local_SiC_Ablation_and_Unit_Design", [sys.executable, "run_local_net_energy_and_cycle_slopes.py"]),
        ("Package 11: Reusable uf_audit package, gapped CSV, models & live demo CLI tests",
         root, [sys.executable, str(root / "tests" / "test_uf_audit.py")]),
    ]


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    root = _archive_root()
    suites = get_suites(root)

    if argv and argv[0] == "audit":
        ap = argparse.ArgumentParser(prog="uf-audit audit", description="Run 4-layer UF-Audit on any external 1-min UF plant CSV.")
        ap.add_argument("--input", type=Path, required=True, help="Path to 1-min telemetry CSV.")
        ap.add_argument("--output-dir", type=Path, default=Path("./uf_audit_out"), help="Directory for 5 audit JSON/CSV reports.")
        ap.add_argument("--timestamp-col", type=str, default="timestamp", help="Timestamp column name (default: timestamp; pass '' to skip alignment).")
        ap.add_argument("--pressure-col", type=str, default="pressure", help="Pressure column name (default: pressure).")
        ap.add_argument("--flow-col", type=str, default=None, help="Optional permeate flow column name.")
        ap.add_argument("--horizon", type=int, default=30, help="Forecast horizon in minutes (default: 30).")
        ap.add_argument("--train-frac", type=float, default=0.5, help="Chronological training/calibration split fraction (default: 0.5).")
        ap.add_argument("--p-cut", type=float, default=None, help="Optional explicit active pressure cutoff (overrides 256-bin Otsu).")
        ap.add_argument("--q-cut", type=float, default=None, help="Optional explicit active flow cutoff (overrides 256-bin Otsu).")
        ap.add_argument("--otsu-scale", type=float, default=1.0, help="Multiplier applied to 256-bin Otsu cutoff when p-cut/q-cut omitted (default: 1.0).")
        ap.add_argument("--threshold-quantile", type=float, default=0.95, help="Upper-limit threshold quantile on training prefix (default: 0.95).")
        ap.add_argument("--deadband", type=float, default=None, help="Optional hysteresis deadband D in native pressure units.")
        args = ap.parse_args(argv[1:])
        ts_col = args.timestamp_col if args.timestamp_col else None
        res = audit_plant_csv(
            input_csv=args.input,
            output_dir=args.output_dir,
            timestamp_col=ts_col,
            pressure_col=args.pressure_col,
            flow_col=args.flow_col,
            horizon=args.horizon,
            train_frac=args.train_frac,
            p_cut=args.p_cut,
            q_cut=args.q_cut,
            otsu_scale=args.otsu_scale,
            threshold_quantile=args.threshold_quantile,
            deadband=args.deadband,
        )
        print(json.dumps(res, indent=2))
        return 0

    ap = argparse.ArgumentParser(description="UF-Audit v1.0 — Reusable UF benchmarking toolkit & verification CLI.")
    ap.add_argument("--verify-all", action="store_true", help="Run all 11 offline & live-package verification suites (default).")
    ap.add_argument("--list", action="store_true", help="List bundled modules and exit.")
    args = ap.parse_args(argv)
    if args.list:
        for i, (label, cwd, cmd) in enumerate(suites, 1):
            print(f"{i:2d}. {label}\n    cd {cwd.name} && {' '.join(cmd[1:])}")
        return 0

    t0 = time.time()
    n_tot = len(suites)
    print(f"=== UF-Audit v1.0: Running all {n_tot} manuscript audit & live package verification suites ===")
    for i, (label, cwd, cmd) in enumerate(suites, 1):
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
        status = "PASS" if r.returncode == 0 else f"FAIL (rc={r.returncode})"
        tail = (r.stdout.strip().splitlines() or [r.stderr.strip()])[-1][:95]
        print(f"  [{i:2d}/{n_tot} {status}] {label}\n           -> {tail}")
        if r.returncode != 0:
            print(r.stderr)
            return r.returncode
    print(f"\n[ALL {n_tot}/{n_tot} UF-AUDIT VERIFICATION SUITES PASSED IN {time.time() - t0:.1f} s!]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
