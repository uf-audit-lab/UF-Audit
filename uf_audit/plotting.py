"""Publication-ready 4-panel diagnostic plotting for UF-Audit CLI (--plot)."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def save_diagnostic_figure(
    output_path: Path,
    summary: dict,
    rank_df: pd.DataFrame,
    abc_df: pd.DataFrame,
    quant_df: pd.DataFrame,
    alarm_df: pd.DataFrame,
) -> Path | None:
    """Render a 2x2 diagnostic figure summarizing Layers 1-4 (requires optional matplotlib)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
    })

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.6), facecolor="white")
    fig.subplots_adjust(hspace=0.36, wspace=0.28, top=0.90, bottom=0.09, left=0.14, right=0.96)
    src_name = Path(summary.get("input_csv", "plant.csv")).name
    freq_lbl = summary.get("grid_alignment", {}).get("freq", "1min")
    from . import __version__
    fig.suptitle(f"UF-Audit (v{__version__}) Four-Layer Diagnostics — {src_name} ({freq_lbl})",
                 fontsize=12.0, fontweight="bold", color="#0F172A", y=0.965)

    # (a) Layer 2 Dual-Weight Model Ranking (prefer FMean target if present)
    ax = axes[0, 0]
    if len(rank_df):
        tgts = rank_df["target"].unique().tolist()
        t_pick = next((t for t in tgts if str(t).startswith("FMean")), tgts[0])
        sub = rank_df[rank_df["target"] == t_pick].sort_values("MAE_E", ascending=True)
        y = np.arange(len(sub))
        h = 0.36
        ax.barh(y - h / 2, sub["MAE_E"], height=h, color="#2563EB", alpha=0.88, label="Episode-equal MAE$_E$")
        ax.barh(y + h / 2, sub["MAE_O"], height=h, color="#0D9488", alpha=0.82, label="Origin-equal MAE$_O$")
        ax.set_yticks(y)
        ax.set_yticklabels(sub["model"], fontsize=7.2)
        ax.invert_yaxis()
        ax.set_xlabel(f"{t_pick} MAE (native units)", fontsize=8.5, fontweight="bold")
        ax.set_title("(a) Layer 2: Dual-Weighting Benchmark", fontsize=9.5, fontweight="bold")
        ax.legend(fontsize=7.2, frameon=True, loc="lower right")
        ax.grid(axis="x", ls=":", lw=0.5, color="#CBD5E1")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # (b) Layer 1 Ordered A->B->C Censoring Leakage
    ax = axes[0, 1]
    if len(abc_df):
        tgts = abc_df["target"].unique().tolist()
        t_pick = next((t for t in tgts if str(t).startswith("Point")), tgts[0])
        sub = abc_df[abc_df["target"] == t_pick]
        xs = [0, 1, 2]
        palette = ["#2563EB", "#DC2626", "#16A34A", "#7C3AED", "#D97706"]
        for k, (_, row) in enumerate(sub.iterrows()):
            vals = [row["StageA_MAEE"], row["StageB_MAEE"], row["StageC_MAEE"]]
            if all(np.isfinite(vals)):
                ax.plot(xs, vals, marker="o", lw=1.7, color=palette[k % len(palette)], label=row["model"])
        ax.set_xticks(xs)
        ax.set_xticklabels(["Stage A\n(Full)", "Stage B\n(Survivors)", "Stage C\n(Trimmed)"], fontsize=8.0)
        ax.set_ylabel(f"{t_pick} MAE$_E$", fontsize=8.5, fontweight="bold")
        ax.set_title("(b) Layer 1: Ordered A→B→C Censoring Bias", fontsize=9.5, fontweight="bold")
        ax.legend(fontsize=7.0, frameon=True, loc="best")
        ax.grid(ls=":", lw=0.5, color="#CBD5E1")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # (c) Layer 3 Eq. (12) Analytical vs Empirical Quantization SNR
    ax = axes[1, 0]
    if len(quant_df):
        rnd = quant_df[quant_df["mode"] == "round"].sort_values("delta")
        flr = quant_df[quant_df["mode"] == "floor"].sort_values("delta")
        if len(rnd):
            ax.loglog(rnd["delta"], rnd["theoretical_SNR"], "k--", lw=1.3, label="Eq. (12) analytical")
            ax.loglog(rnd["delta"], rnd["empirical_SNR"], "o-", color="#2563EB", lw=1.6, label="Empirical (round)")
        if len(flr):
            ax.loglog(flr["delta"], flr["empirical_SNR"], "s:", color="#DC2626", lw=1.4, label="Empirical (floor)")
        ax.set_xlabel("Quantization step Δ (native units)", fontsize=8.5, fontweight="bold")
        ax.set_ylabel("Horizon ΔP SNR", fontsize=8.5, fontweight="bold")
        q_s = summary.get("quantization", {})
        ax.set_title(f"(c) Layer 3: Sensing Bounds (native Π$_q$={q_s.get('native_Pi_q', 'n/a')})", fontsize=9.5, fontweight="bold")
        ax.legend(fontsize=7.2, frameon=True, loc="lower left")
        ax.grid(True, which="both", ls=":", lw=0.45, color="#CBD5E1")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # (d) Layer 4 ANSI/ISA-18.2 Alarm Frontier
    ax = axes[1, 1]
    if len(alarm_df):
        tgts = alarm_df["target"].unique().tolist()
        t_pick = next((t for t in tgts if str(t).startswith("FMean")), tgts[0])
        sub = alarm_df[alarm_df["target"] == t_pick]
        ax.axvspan(0.05, 1.0, color="#DCFCE7", alpha=0.55, label="Ideal ≤1/d")
        ax.axvspan(1.0, 5.0, color="#DBEAFE", alpha=0.55, label="Tolerable ≤5/d")
        ax.axvspan(5.0, 50.0, color="#FEE2E2", alpha=0.50, label="Overload >5/d")
        markers = ["o", "s", "*", "D"]
        colors = ["#64748B", "#2563EB", "#0F766E", "#7C3AED"]
        pts = []
        for k, (_, row) in enumerate(sub.iterrows()):
            xv = max(0.08, float(row["AllDay_False_Annunc_per_day"]))
            yv = float(row["FirstPass_Deb3_Recall_pct"])
            pts.append((k, xv, yv, str(row["strategy"])))
            ax.scatter([xv], [yv], s=(140 if k == 2 else 75), marker=markers[k % 4],
                       color=colors[k % 4], edgecolor="#0F172A", lw=0.8, zorder=5)
        # Collision-free label placement (handles identical or tightly clustered points)
        placed = []
        for k, xv, yv, lbl in sorted(pts, key=lambda t: (t[2], t[1], t[0])):
            lx = np.log10(xv)
            oy = 6
            need_arrow = False
            while any(abs(lx - plx) < 0.95 and abs((yv + oy * 0.65) - py_eff) < 11.0 for plx, py_eff in placed):
                oy += 17
                need_arrow = True
            if yv > 88 and oy > 0:
                oy = -15
                while any(abs(lx - plx) < 0.95 and abs((yv + oy * 0.65) - py_eff) < 11.0 for plx, py_eff in placed):
                    oy -= 17
                    need_arrow = True
            placed.append((lx, yv + oy * 0.65))
            ox = 10 if need_arrow else 7
            arr_kw = dict(arrowstyle="-", color="#64748B", lw=0.65) if need_arrow else None
            ax.annotate(lbl, (xv, yv), xytext=(ox, oy),
                        textcoords="offset points", fontsize=6.8, fontweight="bold", color="#0F172A",
                        arrowprops=arr_kw)
        ax.set_xscale("log")
        ax.set_xlim(0.06, max(12.0, float(sub["AllDay_False_Annunc_per_day"].max()) * 2.2))
        ax.set_ylim(-5, 108)
        ax.set_xlabel("All-day false annunciations (day$^{-1}$, log)", fontsize=8.5, fontweight="bold")
        ax.set_ylabel("Strict first-passage recall (%)", fontsize=8.5, fontweight="bold")
        ax.set_title(f"(d) Layer 4: ANSI/ISA-18.2 Frontier ({t_pick})", fontsize=9.5, fontweight="bold")
        ax.grid(ls=":", lw=0.45, color="#94A3B8")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    output_path = Path(output_path)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path
