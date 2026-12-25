# UF-Audit (Environmental Modelling & Software) — Unit Scale, Archive Mapping & Multi-Modal Provenance

## 1. Local PLC Pressure Scale (`kPa`) & Raw MPa Export Conversion
- The local drinking-water pilot at Shakou Waterworks uses a **19-element tubular silicon carbide (SiC) ceramic UF module** comprising **19 parallel 19-channel elements** (`0.6 m²` per element, `11.4 m²` total active area) sealed inside a vertical **SUS304 stainless-steel housing**, with an **all-SiC sintered selective skin** (`≤60 nm` nominal pores) on a macroporous SiC support.
- Instrumented with two **Danfoss MBS 3000** `0–1,000 kPa` piezoresistive transmitters (EN 60770 typical total accuracy `≤ ±0.5% FS = ±5.0 kPa` per channel; GUM rectangular `1σ` standard uncertainty `2.89 kPa` per channel and `4.08 kPa` differential across `P = P₁ − P₂`, RSS bound `±7.07 kPa`, worst-case linear sum `±10.0 kPa`), the PLC historian exports a bipolar differential pressure register (`pressure_difference_across_membrane`) in **raw MPa units (`0.01 MPa` discrete step = `10 kPa`; `2.89 kPa` `1σ` quantization uncertainty; `5.00 kPa` combined `1σ` GUM standard uncertainty, `±10.00 kPa` at `k = 2`)** alongside electromagnetic permeate flow (`0.01 m³ h⁻¹` step).
- Logged forward filtration spans `+10` to `+340 kPa` (`0.01` to `0.34 MPa`), with active filtration isolated at `P > 10 kPa` (`+20` to `+340 kPa` on the `10 kPa` PLC grid) and `Q > 0.1 m³ h⁻¹`, while periodic reverse-flow water and air-water backwash pulses reach `−190` to `−450 kPa` (`−0.19` to `−0.45 MPa`).
- Throughout `Manuscript.docx` (`Figures 1–7`, `Tables 1–5`), `Supplementary Material.docx` (`Sections S1–S13`, `Tables S1–S22`, `Figs. S1–S13`), and `kPa`-labelled summary tables, all local pressures and dimensional error metrics (`MAE`, `RMSE`, paired gains, confidence intervals, and selection regrets) are reported in **`kPa`**. Where frozen intermediate CSVs inside Module 01 store the raw PLC export in `MPa`, multiplying by `1,000` (`1 MPa = 1,000 kPa`, and `10⁶` for variance) converts directly to `kPa` without affecting relative percentages, rankings, `R²`, or gate invocation rates.
- External public datasets retain their native physical units without cross-plant pooling:
  - **Dryad SWRO pretreatment UF** (`DOI: 10.5068/D1310B`): `PSIG` (`~0.01 PSIG` = `0.069 kPa` native resolution)
  - **Mendeley anaerobic granular-sludge dynamic membrane** (`DOI: 10.17632/v6b6kf6pch.1`): `cm H2O`
  - **Mendeley municipal secondary-effluent UF** (`DOI: 10.17632/3w8khhcv56.1`): `kPa` (`20–150 kPa` constant-pressure runs)

## 2. Supporting Five-Modality Offline Foulant Characterization (`Fig. S13`, `Table S4`, `Fig. S11`)
- Supporting offline coupon assays (water quality turbidity/UV254/CODMn, Malvern laser-diffraction floc size and apparent 3D fractal dimension, ZEISS Sigma 360 FESEM + Oxford EDS, Thermo K-Alpha `C 1s`/`O 1s`/`Al 2p`/`Si 2p` XPS, and Nicolet iN10 ATR-Micro-FTIR) across **Route A** (`PACl`), **Route B** (`PACl + sPAC`), and **Route C** (`Pre-O3 + stepped air-water backwash`) are compiled in Supplementary `Section S2` (`Tables S3–S4`), `Fig. S11`, and `Fig. S13` (source CSVs `FigS13a–g_*.csv` in Module 04).

## 3. Archive Path Cross-Walk (`UF-Audit_EMS_Software_and_Source_Data.zip`)
> Note: Main-text **Figure 2** is the pilot ceramic UF process schematic and IEC 61511 / ANSI/ISA-18.2 instrumentation upgrade architecture (no source CSV). Frozen intermediate CSV filenames inside `01_UF_Core_Forecasting/supplementary_data/` retain their original names for exact SHA-256 verification; the table below maps each path to the final submitted `Manuscript.docx` (`Figures 1–7`, `Tables 1–5`) and `Supplementary Material.docx` (`Sections S1–S13`, `Tables S1–S22`, `Figs. S1–S13`).

| Archive Path (`01_UF_Core_Forecasting/supplementary_data/`) | Final Manuscript / Supplementary Location | Local Pressure Unit in File |
| :--- | :--- | :--- |
| `tables/Table1.csv` | Supplementary `Table S2` & `Fig. S9a,b` (Coverage funnel) | Count (dimensionless) |
| `tables/Table2.csv` | Main `Figure 5` & Supplementary `Table S12` (Held-out MAE) | `kPa` (`PSIG` for Dryad) |
| `tables/Table3.csv` | Supplementary `Table S13` & `Fig. S1` (Paired gains & 95% CIs) | `kPa` (`PSIG` for Dryad) |
| `tables/Table4.csv` | Main `Table 2` & Supplementary `Table S7` (Historical-rule ranks) | `kPa` (`PSIG` for Dryad) |
| `figure_data/Figure1.csv`, `Figure2.csv` | Main `Figure 5` & Supplementary `Table S12` (`P` / `PQ` / `PQT`) | Raw PLC `MPa` (`× 1,000 = kPa`) |
| `figure_data/Figure3.csv` | Main `Figure 3a,b` & Main `Table 2` (Weighting rank flips) | Raw PLC `MPa` (`× 1,000 = kPa`) |
| `figure_data/Figure4.csv`, `FigureS3_plotted_ABC_bridge.csv` | Main `Figure 4`, `Fig. S3` & `Table S9` (`A -> B -> C` censoring) | Raw PLC `MPa` (`× 1,000 = kPa`) |
| `figure_data/Figure5.csv`, `Figure6.csv` | Supplementary `Fig. S5`, `Fig. S6` & `Table S11` | Raw PLC `MPa` (`× 1,000 = kPa`) |
| `s11_s12_attribution_segmentation/` | Main `Figure 3c,d`, `Figs. S7, S9c,d, S10`, `Tables S8, S10` | Raw PLC `MPa` (`× 1,000 = kPa`) |
| `s15_temporal_audit/` | Supplementary `Section S4`, `Table S7` (Cross-period ranks) | Raw PLC `MPa` (`× 1,000 = kPa`) |
| `s16_s18_validation_e06/` | Supplementary `Section S6`, `Table S11` (96-split inner replay) | Raw PLC `MPa` (`× 1,000 = kPa`) |

## 4. Unified CLI & Standalone Module Commands (within `UF-Audit_EMS_Software_and_Source_Data.zip`)
- **Recommended one-command full verification (all 11 suites across Modules 01–07 + reusable `uf_audit` package):**
  - `python uf_audit_cli.py --verify-all` (or after `pip install -e .`: `uf-audit --verify-all`)
- **Apply `UF-Audit` to any external 1-min UF plant CSV:**
  - `python uf_audit_cli.py audit --input <plant_1min.csv> --output-dir ./audit_out`
- **Individual module entry points:**
  1. `01_UF_Core_Forecasting/`: `python run.py verify` | `public-process` | `replay` | `revision-replay` | `e06-audit`
  2. `02_Public_Wastewater_Benchmarks/`: `python run_extension.py all`
  3. `03_Regime_Subgroups_and_R2/`: `python audit_stage_numbers.py`
  4. `04_Figure_Source_Data_CSV/`: All 33 RFC-4180 CSVs backing main Figs. 1, 3–6, Tables 1–4, and Supplementary Figs. S11–S13, Tables S7, S9, S13, S17–S22
  5. `05_Shift_Equivariant_Control/`: `python run_shift_equivariant_control.py`
  6. `06_Dryad_Shift_Equivariant_and_Weight_Ablation/`: `python verify_dryad_ablation.py`, `python run_dryad_active_masked_gru_30lag.py`, `python run_dryad_isa182_quant_audits.py`
  7. `07_Local_SiC_Ablation_and_Unit_Design/`: `python verify_local_ablation.py`, `python run_local_hydraulic_energy_closure.py`, `python run_local_net_energy_and_cycle_slopes.py`
