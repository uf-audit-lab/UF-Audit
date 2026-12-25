# UF-Audit (v1.1.1) — Open-Source Intermittent-Telemetry Benchmarking Software & Source Data Archive (*Environmental Modelling & Software*)

[![UF-Audit CI](https://github.com/uf-audit-lab/UF-Audit/actions/workflows/ci.yml/badge.svg)](https://github.com/uf-audit-lab/UF-Audit/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25626521.svg)](https://doi.org/10.5281/zenodo.25626521)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10–3.14](https://img.shields.io/badge/Python-3.10--3.14-3776AB.svg)](pyproject.toml)

**Manuscript Title:** UF-Audit: Causal benchmarking protocols, sensing-resolution bounds, and adaptive conformal early warning for pressurized ultrafiltration monitoring

## 1. Software Overview & Mandatory EMS Metadata
- **Name of software:** `UF-Audit` (v1.1.1; installable Python package `uf_audit`)
- **Repository:** https://github.com/uf-audit-lab/UF-Audit
- **Permanent Zenodo Archive:** https://doi.org/10.5281/zenodo.25626521 (`v1.1.1`; Concept DOI: https://doi.org/10.5281/zenodo.25623588; prior versions: `v1.1.0` `10.5281/zenodo.25625917`, `v1.0.0` `10.5281/zenodo.25623589`)
- **Developers:** Chunlin Chen, Shui Liu, Xin Yang, Jundong Zhao, Bifan Liang, Yuqian Zeng, Weichen Zeng, and Yunan Gao (Foshan University)
- **Contact:** Yunan Gao (`gaoyunan@fosu.edu.cn`)
- **Year first available:** 2026
- **Hardware required:** Standard CPU workstation (≥8 GB RAM; GPU not required)
- **Software required:** Python 3.10–3.14 (`numpy`, `pandas`, `openpyxl`, `scikit-learn`, `xgboost`, `matplotlib`; optional `numba` for fast `--recompute` GRU retraining, `pytest` for unit tests)
- **Program language:** Python
- **License / Cost:** MIT License (free, open-source)
- **Archive contents:** Reusable 4-layer `uf_audit` package (`protocol`, `models`, `quantization`, `alarm`, `plotting`, `cli`), interactive Jupyter tutorial (`examples/tutorial_uf_audit.ipynb`), two ready-to-run cross-process public demos (`examples/demo_dryad_uf.csv` in PSIG; `examples/demo_anaerobic_dm.csv` in cm H2O), `tests/test_uf_audit.py`, `.github/workflows/ci.yml`, unified CLI, 7 audit modules, and 33 RFC-4180 CSV datasets mapped 1:1 to main **Figs. 1–7** and **Tables S1–S22**.

## 2. Quick Start: Cross-Process Live Demos & External Utility CSV Auditing
Clone the repository (or extract `UF-Audit_EMS_Software_and_Source_Data.zip`):

```bash
git clone https://github.com/uf-audit-lab/UF-Audit.git
cd UF-Audit
pip install -r requirements.txt
pip install -e . --no-deps   # installs the `uf-audit` command (optional)

# 1. Dryad seawater UF live demo (CC0 1.0, PSIG, 1-min, strict 60-min purge, --plot 4-panel diagnostics):
uf-audit audit --input examples/demo_dryad_uf.csv --output-dir ./demo_dryad_out --pressure-col pressure --flow-col flow --plot

# 2. Anaerobic dynamic-membrane wastewater demo (CC BY 4.0, cm H2O, zero code edits, 1-min & 5-min):
uf-audit audit --input examples/demo_anaerobic_dm.csv --output-dir ./demo_dm_1min --pressure-col pressure --p-cut 0.0 --plot
uf-audit audit --input examples/demo_anaerobic_dm.csv --output-dir ./demo_dm_5min --pressure-col pressure --p-cut 0.0 --freq 5min --horizon 30 --plot

# 3. Apply directly to any external intermittent environmental/water SCADA CSV (arbitrary --freq):
uf-audit audit --input path/to/your_plant.csv --output-dir ./audit_out --pressure-col pressure --flow-col flow --freq 1min --horizon 30 --purge-minutes 60 --plot
```

**Python Plugin API (benchmark any scikit-learn compatible estimator inside `UF-Audit`):**
```python
from sklearn.linear_model import Ridge, HuberRegressor
import uf_audit

summary = uf_audit.audit_plant_csv(
    "examples/demo_dryad_uf.csv", "./plugin_out",
    pressure_col="pressure", flow_col="flow", freq="1min", purge_minutes=60.0,
    custom_models={"Ridge10": Ridge(alpha=10.0), "Huber": HuberRegressor(max_iter=300)},
    plot=True,
)
```
See `examples/tutorial_uf_audit.ipynb` for a complete interactive walkthrough.

**Four-layer pipeline outputs** (five structured data files + optional `uf_audit_diagnostics.png` in `--output-dir`):
1. `uf_audit_summary.json` — Strict regular-grid alignment (`align_to_regular_grid`, arbitrary `--freq`, NaN on gaps, zero interpolation), 256-bin Otsu or custom cutoffs, verified zero-overlap chronological split (`purge_minutes >= max(60, horizon)`), Kalman tuned parameters, physically scaled default deadband `D`, and Eq. (12) `Π_q` sensor-step budgets.
2. `dual_weight_ranking.csv` — Identical-support `MAE_E`/`MAE_O`/`RMSE`/`R^2` rankings across **both `Point_h` and `FMean_h`** for all **9 built-in models** (five zero-parameter baselines: `Persistence`, `HMean10/30`, `Masked-HMean10/30`; plus four causal learners: `ActiveMaskedNLinear` [L2-regularized stochastic subgradient L1 via `SGDRegressor`], `DampedKalmanFilter1D` [Eq. 9], `DeltaPL1XGBoost` [with causal `t_active` and bounded `P/Q_eff`], and `LeakyCausalRLS`) alongside any user-supplied `custom_models`. (*Backend note:* if `xgboost` is not installed in a minimal environment, `DeltaPL1XGBoost` automatically falls back to `scikit-learn`'s `HistGradientBoostingRegressor(loss="absolute_error")`, passing all 11/11 suites with minor third-decimal differences [~0.01–0.03 native units] on live demos.)
3. `abc_censoring_audit.csv` — Ordered `A -> B -> C` exit-transition leakage decomposition (`Eqs. 6–7`) across both `Point_h` and `FMean_h`.
4. `quantization_snr_audit.csv` — Native step `Δ`, horizon `ΔP_rms`, `Π_q`, and round/floor SNR sweeps against closed-form `Eq. (12)`.
5. `isa182_alarm_audit.csv` — ANSI/ISA-18.2 episode-reset hysteresis deadband, generalized monotone on-delay debouncing, strict safe-zone first-passage recall, and delay-resolved pre-seeded Online ACI (`Eqs. 10–11`) on the identical purged holdout split.

## 3. Dual Verification Modes: Offline Audit + Live Package CLI (`--verify-all`) vs. Full-Archive Retraining (`--recompute`)
```bash
# Mode A: Offline manuscript table audits + live generic package & dual-process demos (11/11 suites, zero confidential data):
python uf_audit_cli.py --verify-all

# Optional pytest run (mirrors .github/workflows/ci.yml on Ubuntu Python 3.10 & 3.12):
pytest -v tests/test_uf_audit.py
```

- **Suites 1–10 (`Modules 01–07`):** Deterministic offline audits of locked SHA-256 manifests (`176` files in Module 01), bundled CC BY 4.0 wastewater controls (Module 02), operational subgroups & block bootstrap (Module 03), shift-equivariant `ΔH-L1` control (Module 05), sample-matched Dryad ablations, 1-ch & 2-ch mask-preserving GRU checks, ISA-18.2 / Online ACI & analog-noise sweeps (Module 06), and local SiC ablation / dual-bound energy closure / 8/8/7 resistance slopes (Module 07). All 33 CSVs in `04_Figure_Source_Data_CSV/` align 1:1 with main **Figs. 1–7** (`Figure4ab_*`, `Figure4cd_*`, `Figure5_*`, `Figure6_*`, `Figure7ab_*`, `Figure7d_*`) and **Tables S1–S22**.
- **Suite 11 (`tests/test_uf_audit.py`):** Live unit and integration tests verifying gapped arbitrary-frequency alignment (`1min` & `5min`), strict purge separation, all built-in models + custom sklearn plugin hook, Eq. (12) SNR, physically scaled deadbands, `--plot` generation, and live cross-process CLI execution on `examples/demo_dryad_uf.csv` and `examples/demo_anaerobic_dm.csv`.
- **Mode B (`--recompute`):** Independent end-to-end retraining on the full CC0 Dryad SWRO-UF archive (`DOI: 10.5068/D1310B`) is supported via `--recompute` / `--dryad-root` in `06_Dryad_Shift_Equivariant_and_Weight_Ablation/`.

## 4. Data Provenance & Confidentiality
- **Public seawater UF benchmark (Dryad SWRO-UF):** `DOI: 10.5068/D1310B` (CC0 1.0; 142 qualified batches, 295,759 aligned 1-min records; multi-cycle excerpt `UF100–UF124` bundled in `examples/demo_dryad_uf.csv`).
- **Public wastewater controls:** Mendeley Data CC BY 4.0 archives (`DOI: 10.17632/v6b6kf6pch.1` — 21-day excerpt bundled in `examples/demo_anaerobic_dm.csv` — and `DOI: 10.17632/3w8khhcv56.1`).
- **Municipal pilot SCADA:** Raw utility logs from Shakou Waterworks remain subject to utility confidentiality agreements and are available from the corresponding author upon reasonable request; all locked aggregate benchmark tables and 6-h anonymized waveforms are bundled in Module 07.
