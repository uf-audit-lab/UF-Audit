# E06 saved-loss and reconstructed-partition schema

The shared configuration key is `source, window, target, design, scale`. `source` is local/public; `window` is 1–3 within each source; `target` is point30/mean30; `design` is random_minutes/whole_runs/acquisition_batches_purged/forward_purged; `scale` is natural/matched_n. These are retrospective development windows, not later-test periods. In these underlying saved aggregate files, local error columns retain raw 10^-3 cache units (0.01 cache step = 10 kPa; multiply by 1,000 for manuscript kPa); public units are PSIG.

| File | Grain and meaning | Origin |
|---|---|---|
| inner_candidate_scores_saved_aggregate.csv | 352 rows: configuration plus candidate; complete-run-equal `segment_mae` is the selection loss; all original saved metric columns retained | Original saved numerical values; clock/boundary columns omitted |
| validation_design_results_saved_aggregate.csv | 96 configuration results; selected ID, estimability, inner and subsequent MAE, support, discrepancy and regret | Original saved numerical values; clock/boundary columns omitted |
| common_subsequent_candidate_scores_saved_aggregate.csv | 48 rows: source/window/target/candidate; four candidates on one common subsequent support | Original saved numerical values; clock/boundary columns omitted |
| inner_losses_complete_384_grid.csv | Full 96×4 candidate grid; 352 saved values and 32 explicitly not-estimated cells | Derived coverage view, not new loss estimates |
| split_receipts_saved_redacted.json | 96 original receipts, including two original sorted-ID-set hashes each | Clock values and cut timestamps removed; hashes/counts unchanged |
| six_windows_24_selection_rows.csv | Natural-count Point30: all six windows × four designs, with the four common-window candidate errors repeated for convenience | Joined saved aggregates |
| six_windows_24_candidate_rows.csv | Natural-count Point30: six windows × four candidates | Saved common-window aggregates |
| reconstructed_partitions/*_reconstructed_membership.csv.gz | One source/window/target matrix; 12 matrices, 551,652 total matrix rows (overlapping origins across windows/targets; NOT that many independent origins) | New release reconstruction verified against original hashes |
| reconstructed_partitions/partition_hash_and_count_verification.csv | 96 configurations; saved and reconstructed training/validation set hashes and counts | New release receipt |
| reconstructed_partitions/reconstruction_receipt.json | Source-file identities, matrix identities, scope and limitations | New release receipt |

`last` = Persistence; `mean10` = HMean10; `PQ__full_a10` = PQ full-feature Ridge, alpha 10; `PQ__xgb_d2_n150` = PQ XGBoost, depth 2 and 150 trees. The original fixed candidate order resolves equal losses. `selection_regret_DIAGNOSTIC` is the selected candidate's saved subsequent MAE minus the minimum of four saved candidate MAEs on that same subsequent window; it is retrospective and is not a selection input.

Membership matrices contain only these fields:

| Field | Definition |
|---|---|
| sample_token | 128-bit truncated HMAC of source and original sample ID; no original ID is distributed |
| run_token | Corresponding opaque observed-run token; permits run-disjointness/count checks |
| outer_role | `past_pool` for the eligible original pre-window fitting pool; `subsequent` for the original common subsequent origins |
| primary_score_eligible | Original active, complete-run, target-scoreable and PQ-available primary scoring flag |
| fixed_prefix | Original public UF001–UF020 fitting-prefix flag; always false locally |
| design__scale (eight columns) | `T` = retained inner training, `V` = retained inner validation, `U` = eligible past-pool origin unused/removed by that design, `O` = outside the inner pool, in the subsequent window |

The matrices include neither actual timestamps nor P/Q values, original sample/run IDs, raw paths or labels/predictions. They preserve the assigned ID sets and necessary membership metadata, not a timeline from which purge operations can independently be derived.

The HMAC key is privately generated, not distributed and not retained for this supplied reconstruction. Running again gives new opaque tokens. Reproducibility is assessed against the saved split-receipt SHA-256 hashes, support counts, and aggregate selection arithmetic.

`e06-audit` requires only the normal numpy/pandas requirements and no original records. `e06-reconstruct-splits` requires the authorized original frozen workspace layout and the optional reconstruction requirements. It checks original source hashes, binds workspace paths only in memory, blocks fitting/prediction functions, recreates memberships and checks all original set hashes. It does not create missing inner forecasts or model objects, or recalculate model losses.
