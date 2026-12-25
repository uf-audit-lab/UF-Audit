# CC BY wastewater-related membrane extension: reproduction package

This self-contained module (`02_Public_Wastewater_Benchmarks/` within `UF-Audit_EMS_Software_and_Source_Data.zip`) reproduces the two additional public-source wastewater membrane analyses for the manuscript. Core UF forecasting benchmarks (`01_UF_Core_Forecasting/`), operational subgroup audits (`03_Regime_Subgroups_and_R2/`), and figure source-data CSVs (`04_Figure_Source_Data_CSV/`) are co-packaged in sibling directories of this unified archive; restricted local pointwise SCADA records and raw Dryad seawater UF files are not bundled here (obtain the Dryad originals from their official repository, DOI: `10.5068/D1310B`).

## Included sources

- Dynamic membrane: DOI `10.17632/v6b6kf6pch.1`, 67 unchanged TSV files and 95,510 timestamps, analysed as two recorded-head channels in original cm H₂O. A complete TMP correction or undocumented flow channel is not inferred.
- Secondary-effluent UF: DOI `10.17632/3w8khhcv56.1`, all 30 unchanged workbooks from Filtration tests. Twelve fouling files undergo a necessary time-span screen; the other 18 support provenance and quality audits. No verified dynamic pressure series is available, so pressure forecast errors are not computed.

The 97 licensed source files total 8,220,510 bytes. Official SHA-256 values, version identifiers, URLs and retrieval information are retained. Both source datasets are CC BY 4.0; see `LICENSE_AND_ATTRIBUTION.md`.

## Run after extraction

```text
python -m pip install -r requirements.txt
python run_extension.py all
```

Installation is unnecessary if the dependencies are already available. Tested versions: Python 3.12.14, numpy 2.3.5, pandas 3.0.1 and openpyxl 3.1.5. Computation is offline and resolves inputs from the package directory. It requires no original workspace, personal directory, access token or fixed operating-system path. The entry point can also be invoked by its absolute path from another working directory.

Available actions:

```text
python run_extension.py verify
python run_extension.py dynamic
python run_extension.py secondary
python run_extension.py all --output new_results
```

`verify` uses the standard library to validate static package files, all 97 official raw-file hashes and the locked protocol. Computation first verifies inputs, then writes new files to `generated/` or the requested output directory. It never overwrites `expected/`. Any integrity failure or comparison mismatch raises an error.

## Verification scope

Dynamic computation checks all 54 score rows, 1,116 daily sufficient-statistic rows, nine period-coverage rows, 201 daily-coverage rows, support fingerprints and rankings. Secondary computation checks 12 fouling durations, 18 other-stage records, six nominal-pressure summaries and their clock overlaps. Numeric comparisons use absolute/relative tolerance 1e−12; the packaged execution had zero maximum difference for these core numeric outputs. Its record is `verification/packaged_execution.json`; a new run creates `generated/verification_report.json`.

## Layout

`data/` contains unchanged originals and official metadata. `source_file_manifest.csv` maps package-relative paths to source URLs, versions, hashes and retrieval information. `protocol/locked_supplemental_protocol.md` preserves the dated retrospective amendment exactly; SHA-256: `61a33bf206c27a5fb73a676c81db37df373fc89d77abe70466d935439bcafe35`. `code/` contains relocatable processing scripts without training models, external downloaders or bundled libraries. `expected/` retains all reference CSVs and audit JSONs; `generated/` is separate. `docs/` provides methods and boundaries; its shorthand `results/` corresponds to `expected/dynamic_membrane/`. `figures/` and `figure_data/` contain the English extension figure (`WastewaterExtension_EN.*`) in PNG/SVG/PDF and its exact input tables. Frozen images are supplied without a pixel-identical plotting claim; the numerical entry point reproduces their source tables.

Calendar dates are reporting units, not verified filtration cycles or independent replicates. The 53/14-date division is descriptive, not a training/test division. Negative values and plateaus remain; the control nonnegative-history diagnostic uses only the previous 31 values and retains future negatives. The secondary 60-minute screen is necessary but insufficient for pressure forecasting, and numbered files are not automatically independent trials. Sources, scales and errors are not pooled with the original UF records.
