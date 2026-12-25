# Module 07 — Local SiC Ceramic UF Ablation, Causal Active-Time Counter & Separation-Unit Hydraulic Design

Backs main-text **Figs. 1a, 4, 5, 6d**, **Tables 2–4**, and Supplementary **Tables S7, S9, S13, S20–S21**.

## Contents (Locked Aggregate Outputs — No Raw Utility SCADA Included)
- `local_sic_uniform_ablation.csv`: 38-row uniform ΔP-L1, causal `t_active(t)`, 5-seed `L1-MLP`, stabilized leaky `Causal RLS` & stage-stratified non-circular block CIs (`b = 2, 4, 6`).
- `local_within_stage_r2_check.csv`: Within-stage `R_O^2` and `MAEE` synchronized across all models including stabilized leaky `Causal RLS` (`26.05 / 18.30 kPa`).
- `local_sic_october_alarms.csv`: 78-row October threshold reliability (`200 kPa`, `250 kPa`, `270 kPa`) with mathematically monotone 3-min on-delay debouncing and strict first-passage pre-exceedance checks.
- `run_local_sic_reference.py`: Self-contained reference pipeline accepting `--aligned-csv` for authorized utility re-execution.
- `run_local_hydraulic_energy_closure.py`: Deterministic dual-bound hydraulic-energy closure reproducing `Table4_StageC2_CalF6_Hydraulic_Energy_Closure.csv`.
- `run_local_net_energy_and_cycle_slopes.py`: Deterministic verification & recomputation of `Table4_Net_Hydraulic_and_BW_Energy.csv` and strict 21:10-aligned Stage C2 cycle resistance slopes (`n = 8, 8, 7` complete cycles; `TableS17_Local_Cycle_Resistance_Slopes.csv`).
- `verify_local_ablation.py`: Offline verification CLI checking all locked Module 07 tables (including net hydraulic+BW SEC and 8/8/7 Stage C2 OLS resistance slopes).
