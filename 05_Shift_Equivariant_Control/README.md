# Module 05 — Shift-Equivariant Increment-Target (ΔH) and L1 Positive Control (`Table S19`)

## Purpose
Replicates **Supplementary Table S19** (`Section S12`, symmetrical 36-row table plus `HMean30` for 42 full rows) and **Supplementary Fig. S12(d)** directly from the bundled CC BY 4.0 anaerobic granular-sludge dynamic-membrane raw time series (`Mendeley DOI: 10.17632/v6b6kf6pch.1`, located in `../02_Public_Wastewater_Benchmarks/data/dynamic_membrane/`).

The script compares four gradient-boosted tree configurations (`sklearn.ensemble.HistGradientBoostingRegressor`, `max_depth=3`, `max_iter=150`, `learning_rate=0.03`, `l2_regularization=10.0`, `min_samples_leaf=10`, `random_state=42`) alongside deterministic baselines (`Persistence`, `HMean10`, `HMean30`) across three chronologically split evaluation slices:
- `sludge_assisted / full` (baseline shift `−30.879 cm H2O`, `n_train = 74,340`, `n_test = 18,992`, `K = 14` test days; 10,000-draw daily-block bootstrap 95% CIs + deterministic LODO bounds)
- `control / full` (baseline shift `−27.532 cm H2O`, `n_train = 74,340`, `n_test = 18,992`, `K = 14` test days; 10,000-draw daily-block bootstrap 95% CIs + deterministic LODO bounds)
- `control / nonnegative_history` (baseline shift `+7.149 cm H2O`, `n_train = 60,416`, `n_test = 5,663`, `K = 5 < 10` test days; bootstrap CI columns left empty per `Section S7` and deterministic leave-one-day-out `LODO` min–max gain ranges reported instead)

Compared tree formulations:
- `GBDT-Abs-L2` / `GBDT-Abs-L1`: direct absolute-head target `H(t+h)` with 21 absolute history features under squared-error (L2) or absolute-error (L1) loss.
- `GBDT-Delta-L2` / `GBDT-Delta-L1`: shift-equivariant increment target `ΔH = H(t+h) − H(t)` reconstructed as `H(t) + ΔĤ` using 20 purely relative history features (lags `1, 2, 5, 10, 20, 30 min`, rolling 10- and 30-min means/medians/min/max relative to `H(t)`, rolling SDs, OLS slopes, and 1-/10-min differences).

## Usage
From `UF_Audit_EMS_Software_and_Source_Data/05_Shift_Equivariant_Control/`:

```bash
python run_shift_equivariant_control.py
```

## Verification Behavior
- Verifies the SHA-256 hash of every bundled raw pressure TSV file against `../02_Public_Wastewater_Benchmarks/data/dynamic_membrane/metadata/pressure_files.json`.
- Retrains all 24 tree models from scratch (3 slices × 2 horizons `Point30`/`FMean30` × 4 GBDT configurations), computes 10,000-draw daily-block bootstrap 95% CIs strictly when `K >= 10` (`14`-day slices), and computes deterministic leave-one-day-out (`LODO`) min–max gain ranges across all slices (reported in `Table S19` for the `K = 5 < 10 d` non-negative-history slice).
- Asserts exact agreement (`atol=1e-4`) across all 42 rows against the locked reference table `shift_equivariant_dm_control.csv` (byte-identical to `../04_Figure_Source_Data_CSV/Supplementary_TableS19_Shift_Equivariant_DM_Control.csv`).
