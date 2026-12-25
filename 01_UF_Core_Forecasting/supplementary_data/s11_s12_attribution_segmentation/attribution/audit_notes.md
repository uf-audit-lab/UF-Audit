# Attribution audit and denominator correction

Analysis status: retrospective explanation of known fixed-prediction results. The plan was written and hashed before the present additional arithmetic. No model was trained and no threshold was selected anew.

The source pair_episode_contributions, pair_group_contributions and episode_group_coverage tables were reused and numerically reproduced. Source episode_statistics supplied observed duration and origin-date metadata. The unchanged point30 supports contain 132 local episodes / 7,537 origins and 89 public episodes / 73,272 origins. Count, duration and period partitions each reproduce both paired totals; fold-by-group summaries reproduce their fold totals under pooled denominators. Empty public F2 has zero pooled contribution and NA conditional error.

The gate audit reconstructed every fixed threshold from saved gate_score, baseline and ML predictions, with the original applicability masks. It compared all 60 threshold rows against the stored segment_mae, all-prediction adoption, complete-run count and primary origin count. For each originally selected threshold it also verified the saved pointwise adoption vector and hybrid predictions. This is an arithmetic replay, not a new calibration or model validation. See numeric_identity_checks.csv (876 passing checks; maximum absolute numerical discrepancy 1.78e-15).

## Required correction to former S2.3

The statement pairing 11 complete local calibration episodes with 1,325 calibration origins conflated two scopes. The source threshold_selection.csv records n=1325, n_primary=1255, segments=11 and all_segments=12. The pointwise source calibration_predictions.csv.gz gives the same 1,255 complete-support origins using finite observed targets and NOT run_left_censored AND NOT run_right_censored. The remaining 70 origins are in one incomplete episode. In reliability.py, score_predictions computes segment_mae by averaging within each complete episode and then averaging the 11 episode means. That is the loss minimized by the original threshold routine. ml_fraction_all instead uses all 1,325 emitted predictions. Report both denominators, with 1,255 explicitly attached to 11 complete episodes.

Public calibration loss is independently reconstructed using current_active AND features_available AND complete_run AND target_scoreable AND finite target. For each available feature set and both targets this yields 10 complete episodes and 9,956 primary origins, matching complete_runs and primary_n in calibration_threshold_grid.csv. The all-prediction adoption denominator is 43,505. No missing pointwise gate scores prevented recovery of either system's threshold grid.

## Duration semantics and overlap

observed_proxy_minutes equals (run_end−run_start)/60 seconds + 1 and is the temporal extent of observed one-minute bins. elapsed_endpoint_minutes is separately retained. Do not rename the origin-count groups “duration groups.” The public crosswalk demonstrates non-equivalence: 8 episodes with 2–29 scoreable origins have observed duration >30–120 min. The duration partition, origin-count partition, folds, pooled rows and pairwise comparisons overlap and cannot be added across one another. Their contributions describe weighting and composition; they establish no physical cause, independent replicate, verified filtration cycle or new predictive improvement.

## Figure review

PNG and SVG exported from the same exact source table. The main four-panel figure is 14.65 cm wide by 16.6 cm high, with every nonempty tick/axis/legend/annotation text at least 8 pt and panel titles 9 pt. Its saved image was visually reviewed: panel titles, short category labels with episode counts, units, zero lines and the empty-fold marker are legible and uncropped. The original full six-panel figure, including duration and numerical labels, is preserved separately with its own source CSV. Color is supplemented by hatching. System-specific pressure units and scales are explicit; within-system panels share axes. Final typography should still be checked after insertion into the manuscript layout. No journal-specific compliance claim is made.

## Replay

From the project root, run work/.venv/Scripts/python.exe src/attribution/analyze_attribution.py, then build_figure.py (full attachment), build_main_figure.py (four-panel manuscript figure) and prepare_notes.py in the same directory. The analysis script checks the fixed plan and all 21 frozen input hashes before arithmetic. lock_analysis.py intentionally refuses to overwrite the already locked plan. Original source files remain untouched.
