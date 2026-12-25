# E06 loss / split / code evidence audit

The full saved candidate-loss table exists; the originally persisted row-level split-ID archive does not. The latter was reconstructed without fitting and verified against every original hash. Full inner pointwise loss replication remains unavailable from the distributed attachment.

## four-candidate inner losses

- **original_saved**: yes:352 rows / 88 estimable configurations
- **completeness**: all four candidates for every estimable configuration; 32 of 384 grid cells intentionally not estimated
- **release_action**: saved numeric values exported exactly; clock fields removed
- **distribution**: de-identified aggregate study data included in companion reproducibility archive
- **evidence**: cache/e06/inner_candidate_scores.csv; controlled_validation.py:219,244
- **limitation**: No independent recomputation of model losses from inner predictions

## 96 configuration selections

- **original_saved**: yes
- **completeness**: 96;88 estimable;8 public forward fallback
- **release_action**: fixed tie-rule, fallback, common-window selection and regret replayed; difference0
- **distribution**: de-identified aggregate companion archive
- **evidence**: validation_design_results.csv; e06_audit_receipt.json
- **limitation**: Selections alone are not complete candidate evidence

## 48 common subsequent candidate errors

- **original_saved**: yes
- **completeness**: 2 systems x3 windows x2 targets x4 candidates
- **release_action**: all saved metrics included; natural Point30 expanded to six-window24row presentation
- **distribution**: de-identified aggregate companion archive
- **evidence**: common_subsequent_candidate_scores.csv
- **limitation**: 22/48 candidate/window/target forecasts absent from selected-only pointwise cache

## actual row-level split memberships

- **original_saved**: no located original row-ID split file; only192 original set hashes
- **completeness**: 96 configs reconstructed;192/192 original hashes and all counts match
- **release_action**: 12 pseudonymous matrices,551652 overlapping matrix rows; clearly reconstructed
- **distribution**: pseudonymous partition matrices included in companion archive (original IDs, timestamps, P/Q and HMAC key omitted)
- **evidence**: split_receipts.json; reconstructed_partitions/reconstruction_receipt.json
- **limitation**: Does not preserve original runtime row ordering; tokens alone cannot independently derive chronological purges

## E06 controller/model/helper implementation

- **original_saved**: yes; controller/model/protocol hashes bound by original plan
- **completeness**: controller plus full model helper plus protocol and historical audit code
- **release_action**: path-neutral reference copies; direct execution disabled; AST bodies equal to source; changes documented
- **distribution**: path-neutral reference source in companion archive; no raw data embedded
- **evidence**: experiment_plan.json; reference_code/e06/source_portability_edits.json
- **limitation**: Reference copies require original frozen input layout; supported new entries never fit

## inner pointwise predictions and inner fitted model objects

- **original_saved**: not persisted by located E06 implementation/archive
- **completeness**: absent
- **release_action**: no fabrication or fitting; gap disclosed
- **distribution**: not included
- **evidence**: controlled_validation.py:165-246 and E06 archive inventory
- **limitation**: Cannot independently recompute every saved inner loss without new fits and authorized inputs

## selected outer pointwise cache

- **original_saved**: yes private archive
- **completeness**: 96 selection groups;26/48 unique candidate/window/target forecasts represented
- **release_action**: historical audit retained by source hash; not redistributed
- **distribution**: excluded from aggregate archive: minute-level pointwise cache omitted
- **evidence**: selected_subsequent_predictions.csv.gz; e06_implementation_review.json
- **limitation**: Not a complete all-candidate outer pointwise archive

## workspace provenance hashes

- **original_saved**: study-file SHA-256 identities
- **completeness**: cryptographic provenance of frozen study artifacts
- **release_action**: source SHA-256 provenance recorded in inventory
- **distribution**: included in companion metadata
- **evidence**: source_inventory.json and README
- **limitation**: Hashes verify exact artifact lineage across replay checks
