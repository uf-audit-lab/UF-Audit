# Module 06 — Sample-Matched Dryad SWRO-UF Ablation, Sequence Controls, Threshold Debouncing & Synthetic Quantization

Backs main-text **Figs. 5, 6a–c**, **Tables 2–3**, and Supplementary **Section S13** (**Tables S18, S20–S22**).

## Self-Contained Scripts
- `uf_audit_forecast_utils.py`: Standalone causal feature engineering, `maee`, Dryad loaders (`load_dryad_processed`, `load_dryad_archive`), forecasting, bootstrap, and monotone debouncing library.
- `run_dryad_sample_matched_ablation.py`: End-to-end sample-matched retraining script (`--processed-dir <processed_dryad>`, generated via `01_UF_Core_Forecasting/run.py public-process`).
- `run_dryad_sequence_conformal_extended.py`: End-to-end Active-Masked 30-Lag NLinear, fair active-masked controls, 1D Kalman filter, Split Conformal/Quantile bounds, and leave-one-cluster Table S18 script.
- `run_dryad_active_masked_gru_30lag.py`: Locked offline audit (default) and full 3-seed Numba/NumPy Active-Masked 30-Lag GRU (`H = 16`, L1 loss) retraining script (`--recompute --processed-dryad-dir <dir>`).
- `run_dryad_isa182_quant_audits.py`: End-to-end & offline verification script for `TableS20_Dryad_Unmasked_30lag_Controls.csv`, `TableS21_PanelE_ISA182_StaticHI_ROC_ACI.csv` (ANSI/ISA-18.2 Static HI+Deadband, RoC, and 30-min-delayed Online ACI), and `TableS22_PanelB_ActiveMasked_NLinear_AnalogNoise.csv` (canonical Table 3a Active-Masked NLinear quantization & coupled analog-noise sweeps).
- `verify_dryad_ablation.py`: Offline verification CLI checking all locked CSVs across Tables S18–S22 (including Panel E and Panel B alignment).

- `TableS20_Dryad_MaskPreserving_GRU_and_Control_Alarms.csv`: Locked 2-channel mask-preserving GRU (`[zero-preserving RMS lag, active_mask]`, `Cal: UF086–UF113` validation early stopping, `H ∈ {16, 32}` → `H=32`) and exact Train P95 `Limit F1 / Chatter` metrics for the Active-Masked Dryad controls.
