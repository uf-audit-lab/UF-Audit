"""UF-Audit (v1.1.1) CLI: generic cross-process intermittent SCADA auditing (arbitrary --freq, strict purge gap, custom sklearn plugins, --plot) + 11/11 verification suites."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from .protocol import (
    align_to_regular_grid,
    segment_active_episodes,
    compute_horizon_targets,
    unmasked_trailing_mean,
    masked_trailing_mean,
    dual_weight_metrics,
    censoring_abc_audit,
)
from .models import (
    ActiveMaskedNLinear,
    DampedKalmanFilter1D,
    DeltaPL1XGBoost,
    LeakyCausalRLS,
    CustomForecasterPlugin,
)
from .quantization import quantization_snr_audit
from .alarm import (
    recommend_deadband,
    apply_hysteresis_deadband,
    online_aci_upper_bound,
    isa182_alarm_audit,
)
from .plotting import save_diagnostic_figure


def audit_plant_csv(
    input_csv: Path,
    output_dir: Path,
    timestamp_col: str | None = "timestamp",
    pressure_col: str = "pressure",
    flow_col: str | None = None,
    freq: str = "1min",
    horizon: float = 30.0,
    purge_minutes: float | None = None,
    debounce_minutes: float = 3.0,
    train_frac: float = 0.5,
    p_cut: float | None = None,
    q_cut: float | None = None,
    otsu_scale: float = 1.0,
    threshold_quantile: float = 0.95,
    deadband: float | None = None,
    include_tree_and_rls: bool = True,
    custom_models: dict[str, Any] | None = None,
    plot: bool = False,
) -> dict:
    """Run the full 4-layer UF-Audit (v1.1.1) pipeline on any external intermittent telemetry CSV.

    Layer 1: Strict regular-grid alignment (--freq; NaN on gaps, zero interpolation), 256-bin Otsu or custom segmentation,
             unified chronological split with explicit purge gap >= max(60, horizon) min, Point/FMean targets, A->B->C censoring.
    Layer 2: Zero-parameter baselines + ActiveMaskedNLinear + DampedKalmanFilter1D (Eq. 9) + DeltaPL1XGBoost (+t_active/flow)
             + LeakyCausalRLS + optional user-supplied sklearn-compatible plugin estimators.
    Layer 3: Native register step estimation, dimensionless Pi_q, and closed-form Eq. (12) quantization SNR sweep.
    Layer 4: ANSI/ISA-18.2 physically scaled hysteresis deadband, generalized monotone on-delay debouncing,
             and delay-resolved Online ACI alarm frontier on the identical purged holdout split.
    """
    t0 = time.time()
    input_csv = Path(input_csv)
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")
    if not (0.1 <= float(train_frac) <= 0.9):
        raise ValueError(f"train_frac must lie in [0.1, 0.9], got {train_frac}")
    if float(horizon) <= 0:
        raise ValueError(f"horizon must be positive minutes, got {horizon}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(input_csv)
    if len(raw) == 0:
        raise ValueError(f"Input CSV '{input_csv}' contains zero rows.")
    if pressure_col not in raw.columns:
        raise ValueError(f"Column '{pressure_col}' not found in {input_csv} (columns: {list(raw.columns)})")

    # Layer 1: Strict regular-grid alignment (arbitrary --freq; NaN on gaps; zero interpolation)
    aligned, grid_meta = align_to_regular_grid(
        raw, timestamp_col=timestamp_col, pressure_col=pressure_col, flow_col=flow_col, freq=freq,
    )
    step_sec = float(grid_meta["step_seconds"])
    step_min = step_sec / 60.0
    horizon_min = float(horizon)
    horizon_steps = max(1, int(round(horizon_min / step_min)))
    eff_purge_min = float(purge_minutes) if purge_minutes is not None else max(60.0, horizon_min)
    purge_steps = max(horizon_steps, int(round(eff_purge_min / step_min)))
    debounce_steps = max(1, int(round(float(debounce_minutes) / step_min)))
    max_bridge_steps = max(1, int(round(2.0 / step_min)))

    df, seg_meta = segment_active_episodes(
        aligned, pressure_col=pressure_col, flow_col=flow_col,
        p_cut=p_cut, q_cut=q_cut, otsu_scale=otsu_scale,
        max_bridge=max_bridge_steps, step_minutes=step_min,
    )
    p = pd.to_numeric(df[pressure_col], errors="coerce").to_numpy(dtype=float)
    q_arr = pd.to_numeric(df[flow_col], errors="coerce").to_numpy(dtype=float) if (flow_col and flow_col in df.columns) else None
    act = df["current_active"].to_numpy(bool)
    comp = df["complete_run"].to_numpy(bool)
    rids = df["run_id"].to_numpy()
    t_act = df["t_active"].to_numpy(dtype=float)
    n = len(df)

    # Dual horizon targets + identical contiguous trailing history support (30 min + current observation)
    w10_steps = max(1, int(round(10.0 / step_min)))
    w30_steps = max(1, int(round(30.0 / step_min)))
    hist_len = w30_steps + 1
    y_pt, y_fm = compute_horizon_targets(p, horizon=horizon_steps)
    hist_ok = (pd.Series(np.isfinite(p).astype(int)).rolling(hist_len, min_periods=hist_len).sum().to_numpy() == hist_len)

    # Unified purged chronological split shared by BOTH Layer 2 (forecasting) and Layer 4 (alarming)
    m_common = comp & hist_ok & np.isfinite(p) & np.isfinite(y_pt) & np.isfinite(y_fm)
    common_idx = np.flatnonzero(m_common)
    if len(common_idx) >= 60:
        split_pos = max(20, min(len(common_idx) - 20, int(round(len(common_idx) * float(train_frac)))))
        split_row = int(common_idx[split_pos])
    else:
        split_row = max(1, min(n - 1, int(round(n * float(train_frac)))))
    tr_end_row = max(0, split_row - purge_steps)
    assert tr_end_row + horizon_steps <= split_row or tr_end_row == 0, "Purge gap violated horizon separation"

    tr_row_mask = np.zeros(n, dtype=bool)
    tr_row_mask[:tr_end_row] = True
    te_row_mask = np.zeros(n, dtype=bool)
    te_row_mask[split_row:] = True

    zero_param = {
        "Persistence": p,
        "HMean10": unmasked_trailing_mean(p, w10_steps),
        "HMean30": unmasked_trailing_mean(p, w30_steps),
        "Masked_HMean10": masked_trailing_mean(p, act, w10_steps),
        "Masked_HMean30": masked_trailing_mean(p, act, w30_steps),
    }

    h_lbl = int(round(horizon_min))
    max_lag_steps = max(1, min(30, horizon_steps))

    # Layer 2: Dual-weighting ranking audit for BOTH Point_h and FMean_h on identical purged holdout
    rank_rows = []
    kalman_params = {}
    split_meta = {
        "train_frac": float(train_frac),
        "purge_minutes": round(eff_purge_min, 2),
        "purge_steps": int(purge_steps),
        "split_row": int(split_row),
        "train_cutoff_row": int(tr_end_row),
        "zero_target_overlap_verified": True,
    }
    for tkey, tlabel, y_tgt in [("point", f"Point{h_lbl}", y_pt), ("fmean", f"FMean{h_lbl}", y_fm)]:
        m_eval_all = comp & hist_ok & np.isfinite(p) & np.isfinite(y_tgt)
        m_eval = m_eval_all & te_row_mask
        m_train = act & np.isfinite(p) & np.isfinite(y_tgt) & tr_row_mask
        split_label = "purged_chronological_holdout"
        if int(m_eval.sum()) < 30 or pd.Series(rids[m_eval]).nunique() < 2:
            m_eval = m_eval_all
            split_label = "full_complete_support"

        nl = ActiveMaskedNLinear(max_lag=max_lag_steps, alpha=1e-3).fit(p, act, y_tgt, train_mask=m_train)
        pr_nl = nl.predict(p, act)

        kf = DampedKalmanFilter1D.tune(
            p, act, y_tgt, rids, cal_mask=(m_eval_all & tr_row_mask), horizon=horizon_steps, target=tkey,
        )
        pr_kf = kf.predict(p, act, horizon=horizon_steps, target=tkey)
        kalman_params[tlabel] = {
            "phi": kf.phi, "q_level": round(kf.q_level, 5),
            "q_slope": round(kf.q_slope, 6), "r_obs": round(kf.r_obs, 4),
        }

        all_models: dict[str, np.ndarray] = {
            **zero_param,
            "ActiveMasked_NLinear_30lag": pr_nl,
            "Damped_Kalman_1D": pr_kf,
        }
        if include_tree_and_rls:
            xgb = DeltaPL1XGBoost(max_lag=max_lag_steps, use_t_active=True).fit(
                p, act, y_tgt, train_mask=m_train, t_active=t_act, flow=q_arr,
            )
            all_models["DeltaP_L1_XGBoost"] = xgb.predict(p, act, t_active=t_act, flow=q_arr)
            rls = LeakyCausalRLS()
            all_models["Leaky_Causal_RLS"] = rls.predict(p, act, y_tgt, horizon=horizon_steps, flow=q_arr)

        if custom_models:
            for cname, est in custom_models.items():
                plug = CustomForecasterPlugin(est, max_lag=max_lag_steps, use_t_active=False).fit(
                    p, act, y_tgt, train_mask=m_train, t_active=t_act, flow=q_arr,
                )
                all_models[f"Custom_{cname}"] = plug.predict(p, act, t_active=t_act, flow=q_arr)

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
    abc_df = censoring_abc_audit(df, pressure_col=pressure_col, horizon=horizon_steps, targets=("point", "fmean"), step_minutes=step_min)
    abc_df.to_csv(output_dir / "abc_censoring_audit.csv", index=False)

    # Layer 3: Sensing resolution & Eq. (12) quantization SNR audit
    q_sum, q_df = quantization_snr_audit(p, act, horizon=horizon_steps)
    q_df.to_csv(output_dir / "quantization_snr_audit.csv", index=False)

    # Layer 4: ANSI/ISA-18.2 hysteresis deadband & delayed Online ACI on the IDENTICAL purged holdout split
    alarm_rows = []
    mhm30 = zero_param["Masked_HMean30"]
    db = float(deadband) if deadband is not None else recommend_deadband(
        q_sum.get("native_step_est", 0.0), q_sum.get("dp_rms", 0.0)
    )
    for tlabel, y_tgt in [(f"Point{h_lbl}", y_pt), (f"FMean{h_lbl}", y_fm)]:
        m_valid = comp & hist_ok & np.isfinite(p) & np.isfinite(y_tgt)
        tr_idx = np.flatnonzero(m_valid & tr_row_mask)
        te_idx = np.flatnonzero(m_valid & te_row_mask)
        if len(tr_idx) < 50 or len(te_idx) < 50:
            continue
        thr = float(np.nanquantile(p[tr_idx], threshold_quantile))
        cal_res = y_tgt[tr_idx] - mhm30[tr_idx]
        cal_res = cal_res[np.isfinite(cal_res)]
        q95 = float(np.quantile(cal_res, 0.95)) if len(cal_res) else 0.0

        y_te = y_tgt[te_idx]
        p_te = p[te_idx]
        pr_te = mhm30[te_idx]
        rids_te = rids[te_idx]
        aci_win = min(int(round(720.0 / step_min)), max(60, len(te_idx) // 3))
        u_aci = online_aci_upper_bound(
            y_te, pr_te, alpha_target=0.05, gamma=0.01,
            window=aci_win, delay=horizon_steps, q_init=q95, init_res=cal_res,
        )

        strategies = [
            ("Unbiased_Masked_HMean30", apply_hysteresis_deadband(pr_te, thr, 0.0, run_ids=rids_te)),
            ("Static_Conformal_q95_D0", apply_hysteresis_deadband(pr_te + q95, thr, 0.0, run_ids=rids_te)),
            (f"Static_HI_Deadband_{db:.2f}", apply_hysteresis_deadband(pr_te, thr - q95, db, run_ids=rids_te)),
            ("Causal_Online_ACI_q95", apply_hysteresis_deadband(u_aci, thr, 0.0, run_ids=rids_te)),
        ]
        for sname, raw_a in strategies:
            am = isa182_alarm_audit(
                y_te, p_te, raw_a, thr=thr, safe_window=horizon_steps,
                run_ids=rids_te, debounce_steps=debounce_steps, step_seconds=step_sec,
            )
            alarm_rows.append({
                "target": tlabel, "strategy": sname,
                "threshold": round(thr, 4), "q95_offset": round(q95, 4),
                "deadband_D": round(db, 4), **am,
            })
    alarm_df = pd.DataFrame(alarm_rows)
    alarm_df.to_csv(output_dir / "isa182_alarm_audit.csv", index=False)

    summary = {
        "uf_audit_version": "1.1.1",
        "input_csv": str(input_csv),
        "runtime_sec": round(time.time() - t0, 3),
        "grid_alignment": grid_meta,
        "segmentation": seg_meta,
        "chronological_split": split_meta,
        "kalman_selected_params": kalman_params,
        "quantization": q_sum,
        "default_deadband_D": round(db, 4),
        "dual_weight_rows": int(len(rank_df)),
        "abc_censoring_rows": int(len(abc_df)),
        "alarm_strategy_rows": int(len(alarm_df)),
    }
    if plot:
        fig_p = save_diagnostic_figure(
            output_dir / "uf_audit_diagnostics.png", summary, rank_df, abc_df, q_df, alarm_df,
        )
        summary["diagnostic_plot"] = str(fig_p) if fig_p is not None else None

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
        ("Package 11: Reusable uf_audit v1.1.1 package, purge, --freq, plugins, --plot & dual-process demos",
         root, [sys.executable, str(root / "tests" / "test_uf_audit.py")]),
    ]


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    root = _archive_root()
    suites = get_suites(root)

    if argv and argv[0] == "audit":
        ap = argparse.ArgumentParser(prog="uf-audit audit", description="Run 4-layer UF-Audit (v1.1.1) on any external intermittent telemetry CSV.")
        ap.add_argument("--input", type=Path, required=True, help="Path to telemetry CSV.")
        ap.add_argument("--output-dir", type=Path, default=Path("./uf_audit_out"), help="Directory for 5 audit JSON/CSV reports (plus optional PNG plot).")
        ap.add_argument("--timestamp-col", type=str, default="timestamp", help="Timestamp column name (default: timestamp; pass '' to skip alignment).")
        ap.add_argument("--pressure-col", type=str, default="pressure", help="Pressure / headloss column name (default: pressure).")
        ap.add_argument("--flow-col", type=str, default=None, help="Optional flow column name (used for Otsu segmentation & P/Q_eff proxy).")
        ap.add_argument("--freq", type=str, default="1min", help="Target regular sampling interval (e.g. '30s', '1min', '5min', '15min'; default: 1min).")
        ap.add_argument("--horizon", type=float, default=30.0, help="Forecast horizon in physical minutes (default: 30).")
        ap.add_argument("--purge-minutes", type=float, default=None, help="Chronological train/test purge gap in minutes (default: max(60, horizon)).")
        ap.add_argument("--debounce-minutes", type=float, default=3.0, help="Monotone on-delay alarm debounce duration in minutes (default: 3).")
        ap.add_argument("--train-frac", type=float, default=0.5, help="Chronological training/calibration split fraction (default: 0.5).")
        ap.add_argument("--p-cut", type=float, default=None, help="Optional explicit active pressure cutoff (overrides 256-bin Otsu).")
        ap.add_argument("--q-cut", type=float, default=None, help="Optional explicit active flow cutoff (overrides 256-bin Otsu).")
        ap.add_argument("--otsu-scale", type=float, default=1.0, help="Multiplier applied to 256-bin Otsu cutoff when p-cut/q-cut omitted (default: 1.0).")
        ap.add_argument("--threshold-quantile", type=float, default=0.95, help="Upper-limit threshold quantile on training prefix (default: 0.95).")
        ap.add_argument("--deadband", type=float, default=None, help="Optional hysteresis deadband D in native units (default: max(0.5*step, 0.5*dp_rms)).")
        ap.add_argument("--no-tree-rls", action="store_true", help="Skip DeltaP_L1_XGBoost and Leaky_Causal_RLS for ultra-fast linear/Kalman-only audits.")
        ap.add_argument("--plot", action="store_true", help="Export 4-panel diagnostic figure uf_audit_diagnostics.png.")
        args = ap.parse_args(argv[1:])
        ts_col = args.timestamp_col if args.timestamp_col else None
        res = audit_plant_csv(
            input_csv=args.input,
            output_dir=args.output_dir,
            timestamp_col=ts_col,
            pressure_col=args.pressure_col,
            flow_col=args.flow_col,
            freq=args.freq,
            horizon=args.horizon,
            purge_minutes=args.purge_minutes,
            debounce_minutes=args.debounce_minutes,
            train_frac=args.train_frac,
            p_cut=args.p_cut,
            q_cut=args.q_cut,
            otsu_scale=args.otsu_scale,
            threshold_quantile=args.threshold_quantile,
            deadband=args.deadband,
            include_tree_and_rls=not args.no_tree_rls,
            plot=args.plot,
        )
        print(json.dumps(res, indent=2))
        return 0

    ap = argparse.ArgumentParser(description="UF-Audit v1.1.1 — Reusable intermittent-telemetry benchmarking toolkit & verification CLI.")
    ap.add_argument("--verify-all", action="store_true", help="Run all 11 offline & live-package verification suites (default).")
    ap.add_argument("--list", action="store_true", help="List bundled modules and exit.")
    args = ap.parse_args(argv)
    if args.list:
        for i, (label, cwd, cmd) in enumerate(suites, 1):
            print(f"{i:2d}. {label}\n    cd {cwd.name} && {' '.join(cmd[1:])}")
        return 0

    t0 = time.time()
    n_tot = len(suites)
    print(f"=== UF-Audit v1.1.1: Running all {n_tot} manuscript audit & live package verification suites ===")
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
