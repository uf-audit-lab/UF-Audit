# UF-Audit (v1.0) — Open-Source Ultrafiltration Benchmarking Software & Source Data Archive (*Environmental Modelling & Software*)

[![UF-Audit CI](https://github.com/uf-audit-lab/UF-Audit/actions/workflows/ci.yml/badge.svg)](https://github.com/uf-audit-lab/UF-Audit/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25623589.svg)](https://doi.org/10.5281/zenodo.25623589)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10–3.14](https://img.shields.io/badge/Python-3.10--3.14-3776AB.svg)](pyproject.toml)

**Manuscript Title:** UF-Audit: Causal benchmarking protocols, sensing-resolution bounds, and adaptive conformal early warning for pressurized ultrafiltration monitoring

## 1. Software Overview & Mandatory EMS Metadata
- **Name of software:** `UF-Audit` (v1.0.0; installable Python package `uf_audit`)
- **Repository:** https://github.com/uf-audit-lab/UF-Audit
- **Permanent Zenodo Archive (v1.0.0):** https://doi.org/10.5281/zenodo.25623589 (concept DOI: `10.5281/zenodo.25623588`)
- **Developers:** Chunlin Chen, Shui Liu, Xin Yang, Jundong Zhao, Bifan Liang, Yuqian Zeng, Weichen Zeng, and Yunan Gao (Foshan University)
- **Contact:** Yunan Gao (`gaoyunan@fosu.edu.cn`)
- **Year first available:** 2026
- **Hardware required:** Standard CPU workstation (≥8 GB RAM; GPU not required)
- **Software required:** Python 3.10–3.14 (`numpy`, `pandas`, `openpyxl`, `scikit-learn`, `xgboost`; optional `numba` for fast `--recompute` GRU retraining, `pytest` for unit tests)
- **Program language:** Python
- **License / Cost:** MIT License (free, open-source)
- **Archive contents:** 42 Python files across the reusable 4-layer `uf_audit` package (`protocol`, `models`, `quantization`, `alarm`, `cli`), `tests/test_uf_audit.py`, `.github/workflows/ci.yml`, unified CLI, and 7 audit modules; 33 RFC-4180 CSV datasets; bundled CC0 14-day public demo (`examples/demo_dryad_14d.csv`).

## 2. Quick Start: Run `UF-Audit` on the Bundled CC0 Demo or Any External 1-Min Plant CSV
Clone the repository (or extract `UF-Audit_EMS_Software_and_Source_Data.zip`):

```bash
git clone https://github.com/uf-audit-lab/UF-Audit.git
cd UF-Audit
pip install -r requirements.txt
pip install -e . --no-deps   # installs `uf-audit` command (optional)

# 1. Immediate live demo on the bundled 14-day CC0 Dryad SWRO-UF holdout slice (10,572 rows, ~2-3 s on CPU):
python uf_audit_cli.py audit --input examples/demo_dryad_14d.csv --output-dir ./demo_out --pressure-col pressure --flow-col flow

# 2. Apply directly to any external 1-min UF/RO/MBR/filter SCADA CSV (columns: timestamp, pressure, [flow]):
uf-audit audit --input path/to/your_plant.csv --output-dir ./audit_out --pressure-col pressure --flow-col flow --horizon 30
```

**Four-layer pipeline outputs** (five structured files in `--output-dir`):
1. `uf_audit_summary.json` — Strict 1-min NaN-preserving grid alignment (`align_to_1min_grid`, zero forward interpolation across gaps), 256-bin Otsu or custom cutoffs (`--p-cut`, `--q-cut`, `--otsu-scale`), Kalman tuned parameters, and Eq. (12) `Π_q` sensor-step budgets.
2. `dual_weight_ranking.csv` — Identical-support (`[t-30, t]` finite history) `MAE_E`/`MAE_O` rankings across **both `Point30` and `FMean30`** for zero-parameter baselines (`Persistence`, `HMean10/30`, `Masked-HMean10/30`), reusable **`ActiveMaskedNLinear`** (30-lag L1), and **`DampedKalmanFilter1D`** (Eq. 9).
3. `abc_censoring_audit.csv` — Ordered `A -> B -> C` exit-transition leakage decomposition (`Eqs. 6–7`) across both `Point30` and `FMean30`.
4. `quantization_snr_audit.csv` — Native step `Δ`, `ΔP30,rms`, `Π_q`, and round/floor SNR sweeps against closed-form `Eq. (12)`.
5. `isa182_alarm_audit.csv` — ANSI/ISA-18.2 episode-reset hysteresis deadband, monotone 3-min on-delay debouncing, strict safe-zone first-passage recall, and 30-min-delayed pre-seeded Online ACI (`Eqs. 10–11`).

## 3. Dual Verification Modes: Offline Audit + Live Package CLI (`--verify-all`) vs. Full-Archive Retraining (`--recompute`)
```bash
# Mode A: Offline manuscript table audits + live generic package & CC0 demo execution (11/11 suites, ~45 s, zero confidential data):
python uf_audit_cli.py --verify-all

# Optional pytest run (mirrors .github/workflows/ci.yml):
pytest -v tests/test_uf_audit.py
```

- **Suites 1–10 (`Modules 01–07`):** Deterministic offline audits of locked SHA-256 manifests (`176` files in Module 01), bundled CC BY 4.0 wastewater controls (Module 02), operational subgroups & block bootstrap (Module 03), shift-equivariant `ΔH-L1` control (Module 05), sample-matched Dryad ablations, 1-ch & 2-ch mask-preserving GRU checks, ISA-18.2 / Online ACI & analog-noise sweeps (Module 06), and local SiC ablation / dual-bound energy closure / 8/8/7 resistance slopes (Module 07).
- **Suite 11 (`tests/test_uf_audit.py`):** Live unit and integration tests verifying gapped-timestamp NaN alignment, reusable `ActiveMaskedNLinear` & `DampedKalmanFilter1D`, Eq. (12) SNR, episode-reset alarm bounds, Module 06 recompute helpers, and live CLI execution on `examples/demo_dryad_14d.csv`.
- **Mode B (`--recompute`):** Independent end-to-end retraining on the full CC0 Dryad SWRO-UF archive (`DOI: 10.5068/D1310B`) is supported via `--recompute` / `--dryad-root` in `06_Dryad_Shift_Equivariant_and_Weight_Ablation/` (`run_dryad_sequence_conformal_extended.py`, `run_dryad_active_masked_gru_30lag.py`, `run_dryad_isa182_quant_audits.py`).

## 3b. Figure-to-CSV Archive Mapping Note
Because the `UF-Audit` software architecture diagram was placed in Section 2.6 as main-text **Figure 3** (shifting main result figures sequentially to **Figures 4–7**), immutable SHA-256-locked CSV filenames preserve their original labels: `Figure4_Ordered_ABC_Filtering.csv` backs main **Fig. 5**, and `Figure6ab_Dryad_Synthetic_Quantization_Curve.csv` / `Figure6d_Local_SiC_Unit_Design_Tradeoff.csv` back main **Fig. 7** (see Supplementary Material Archive Naming Note).

## 4. Data Provenance & Confidentiality
- **Public seawater UF benchmark (Dryad SWRO-UF):** `DOI: 10.5068/D1310B` (CC0 1.0; 142 qualified batches, 295,759 aligned 1-min records; 14-day holdout excerpt bundled in `examples/demo_dryad_14d.csv`).
- **Public wastewater controls:** Mendeley Data CC BY 4.0 archives (`DOI: 10.17632/v6b6kf6pch.1` and `DOI: 10.17632/3w8khhcv56.1`).
- **Municipal pilot SCADA:** Raw utility logs from Shakou Waterworks remain subject to utility confidentiality agreements and are available from the corresponding author upon reasonable request; all locked aggregate benchmark tables and 6-h anonymized waveforms are bundled in Module 07.
