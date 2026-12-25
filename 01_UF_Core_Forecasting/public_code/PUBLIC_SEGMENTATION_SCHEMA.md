# Public segmentation check: locked controls and output schema

Run from the attachment directory in the Python environment specified in `requirements.txt`:

```text
python run.py public-process --raw-dir "path/to/data in UF-RO system" --out-dir public_processed
python run.py public-segmentation-check --processed-dir public_processed --out-dir public_segmentation_checked
python public_code/public_segmentation_boundary_check.py --out-file synthetic_boundary_check.json
```

The first two commands are a complete public raw-to-fixed-history/segmentation-check chain. The last command is an optional synthetic test, not another manuscript compute entry point. Each output location must be new/empty. No input is overwritten. Public raw files must be provided separately. No private local minute, support, trajectory or prediction table is needed or distributed.

## Inputs and locked controls

`--processed-dir` must contain `public_minute.csv.gz`, `public_origins.csv.gz`, `source_snapshot.json` and `public_processing_check.json` produced by `public-process`. The snapshot's 180 extracted-file hashes and the upstream PASS receipt are checked against `public_metadata/file_audit.json`. This compares the study's admitted identity; it does not authenticate an official archive. SHA-256 hashes of all four input files are saved before and checked after execution. Gzip hashes may change with encoding/compression details; decoded values are the scientific comparison.

`public_metadata/segmentation_controls.json` and its SHA-256 sidecar fix all nine variants, the original threshold values, target/historical windows, eligibility, completeness, bridge policy, five original validation batch ranges, comparison pools and numerical tolerance. The original plan, state threshold and fold-file hashes are retained. Thresholds are reused without refitting. Original plan status was a retrospective diagnostic locked before its nine-variant analysis, not prospective preregistration.

The controls originate in the unchanged historical analysis. The public-only aggregate reference CSVs (`reference_public_segmentation_scores.csv`, `reference_public_segmentation_coverage.csv`) contain only public rows; they are loaded after reconstruction and scoring. No local rows or cached pointwise forecasts enter the new calculation. Public metadata `reference_public_forward_folds.csv` documents original validation counts and empty complete-segment fold.

## Numeric and state conventions

- Pressure/MAE units: PSIG. Flow threshold units: GPM. No scaling or unit conversion.
- `point30`: pressure at t+30. Target `mean30`: mean pressure t+1 through t+30 inclusive.
- Prediction `pred_last`: pressure t. `pred_mean10`: mean t−9 through t. `pred_mean30`: mean t−29 through t.
- A candidate requires 31 finite pressure/flow gridpoints t−30 through t in one valid-clock original block. Target scoreability retains the original future availability/finite pressure and chronological partition-window requirements. Future unscoreable candidates still exist and receive historical-rule predictions.
- State −1 = unknown (invalid clock or nonfinite P/Q), 0 = known low, 1 = both pressure and flow strictly above the variant's locked thresholds.
- Complete means the state run has an existing known adjacent point on each side in its original block. A block endpoint or an adjacent unknown censors the run. No new whole-window-active requirement is applied.
- Bridge1/bridge2 act once on original known low runs of at most one/two points, bounded by active states, within one source key and block. Missing minutes are rejected; unknowns and source/epoch/block boundaries are not bridged.
- Public validation folds are the original whole-batch ranges 21–33, 34–46, 47–59, 60–72, 73–85. The second fold has zero complete baseline segments and is retained.
- Floating comparisons use absolute tolerance 1e−10 and relative tolerance 1e−12; all support/segment counts, categories, NA masks and ranks compare exactly. Separate array arithmetic can differ from historical rolling means by floating roundoff.

## Output files

|File|Rows/granularity|Meaning|
|---|---|---|
|`public_rule_predictions.csv.gz`|154,063 development candidates|Independently rebuilt windows, labels, eligibility, fixed historical predictions, and original fold assignment.|
|`public_segment_registry.csv.gz`|One state run per variant|All active, low and unknown runs within development batches; includes censored runs.|
|`public_support_{target}_{variant}.csv.gz`|18 files, one row per eligible origin|Explicit support membership and variant/baseline/common-pool flags, reconstructed from minute data.|
|`public_support_membership_checks.csv`|18 target/variant rows|Support/segment counts and SHA-256 of ordered sample ID/run pairs, for comparing future reruns. This digest is computed from the new output; it is not a claim of comparison to a separately saved old pointwise-support digest.|
|`public_segmentation_scores.csv`|432 rows|2 targets × 9 variants × 3 models × [2 full-pool + 3 pairwise + 3 all-nine weighting definitions].|
|`public_segmentation_coverage.csv`|18 rows|Original candidate scope, activity/completeness, eligible/new/lost/common support and bridged-point counts.|
|`public_fold_support.csv`|90 rows|2 targets × 9 variants × 5 original folds, including empty fold supports.|
|`public_segmentation_comparison_receipt.json`|One receipt|Inputs/controls/code/output SHA-256, provenance boundaries, comparison counts/differences, execution scope and status. Written only after all comparisons pass.|

Only aggregate result CSVs and the receipt are included in `supplementary_data/s15_temporal_audit/` and `verification/`. Newly generated public pointwise files stay in the user-specified output directory. This package does not contain or request private local pointwise data.

## Column definitions

**Rule predictions:** `sample_id` is original block ID plus grid timestamp; `batch_id` is chronological UF batch ID; `source_file` is a path relative to the externally supplied public raw directory; `time_block_id` is original source/epoch continuous-block ID; `partition` is original train/calibration/test assignment; `timestamp` is forecast-origin grid time; `history_start=t−30`, `target_end=t+30`; `history_pq_complete`, `future_grid_available`, `support_inside_partition`, `{target}_scoreable` are Boolean eligibility descriptors; `point30`, `mean30` are labels (NA if unscoreable); `pred_last`, `pred_mean10`, `pred_mean30` are reconstructed pressure predictions; `fold` is the original validation fold. The public check validates all 291,649 processed candidates before selecting these 154,063 development candidates.

**Registry:** `run_index` is a per-variant numerical indexing key; `v_run` is the original-compatible block plus `_S####` run identifier; `source_group` is batch ID; `block` is original continuous block ID; `state`, `start`, `end`, `complete`, `minutes`, `source_files` describe the state run; `system` is always `public`; `variant` is one of baseline, P090, P110, Q090, Q110, PQ090, PQ110, bridge1, bridge2.

**Support:** `sample_id`, `fold`, `batch_id`, `timestamp`, `v_run`, `v_start`, `v_end`, `v_complete`, `in_baseline`, `in_all9_common`, `system`, `target`, `variant`. Every row has current active state, a complete variant run and a scoreable finite target. `in_baseline` identifies the pairwise baseline overlap. `in_all9_common` is intersection of all nine reconstructed supports for that target. Rows are ordered by fold, timestamp, sample ID. The membership digest joins `sample_id|v_run` with newline characters, including a final newline.

**Scores:** keys are `system,target,variant,pool,weighting,model`. `pool` is `variant_full_available`, `pairwise_with_baseline`, or `all9_common`. `weighting=point` averages absolute errors over supported origins; `segment_variant` first averages within variant-defined runs and then equally over surviving runs; `segment_baseline` uses baseline run IDs on the same common origins and appears only for common pools. `mae` is the resulting PSIG error; `n_origins`, `n_segments`, `n_baseline_segments` are the supported origin, variant run and overlapping baseline-run counts. For full pools, the last field counts only origins that also belonged to baseline support. `rank` ranks the three history rules by MAE using minimum tied ranks within the same target/variant/pool/weighting.

**Coverage:** `candidate_pool` is the original validation-candidate count; `active_candidates` and `complete_active_candidates` precede target scoreability; `eligible_origins` and `eligible_segments` require active/complete/scoreable; `original_cached_origins` and `reconstructed_origins` retain historical provenance categories (the original public analysis cached all eligible origins, so the latter is zero), while this new check independently reconstructs all predictions and never reads those caches; `prediction_coverage` is the finite fixed-rule coverage fraction; `common_with_baseline`, `baseline_origins`, `new_vs_baseline`, `lost_vs_baseline`, `all9_common` are origin counts; `bridged_gridpoints` counts changed low-to-active minute points across development blocks, including those that may not become eligible origins. `system,target,variant` identify the row.

**Fold support:** `target,variant,fold,candidate_origins,eligible_origins,eligible_segments`; zero values are preserved. No fold is silently discarded or redefined. No model training/purging is performed by this historical-rule check; the original training-label purge does not remove validation origins.

**Receipt:** `comparisons` separately records full candidate window/label reconstruction, 432 saved-score comparisons and 18 saved-coverage comparisons. `controls_sha256`, `implementation_sha256`, `processed_input_sha256`, `output_sha256` record files actually used/produced; `provenance` states the study-manifest identity limit. Boolean scope fields explicitly record no local pointwise input, no cached pointwise forecast input, no original algorithm calls, no model fits or threshold refits, and no bridged unknowns. Synthetic boundary receipts are separate from the real-data receipt.
