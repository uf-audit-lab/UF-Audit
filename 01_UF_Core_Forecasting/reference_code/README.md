# Reference scripts requiring the private input layout

These two scripts document the original revision computations. They are not invoked by any `run.py` command and are not standalone reproducible from the files in this attachment.

- `attribution_analyze_attribution.py` requires the original project-relative files listed in `supplementary_data/s11_s12_attribution_segmentation/attribution/retrospective_analysis_locked.json`, including restricted saved pointwise calibration predictions for the gate-threshold audit. The attached aggregate replay covers contribution arithmetic; the threshold-grid results are supplied as previously audited aggregate results only.
- `segmentation_analyze.py` requires the original project-relative files listed in `supplementary_data/s11_s12_attribution_segmentation/segmentation/plan_locked.json`, including local minute/origin files and fixed pointwise public prediction caches. It can reconstruct segments and supports only when those authorized original inputs are available. This package does not include those restricted local inputs, support-level outputs, or trajectory CSVs.

For an authorized private rerun, the researcher must prepare the documented original project layout, set `PRIVATE_RESEARCH_ROOT` to that project root, and place the relevant script with its original lock/receipt files in a separate writable analysis directory. The code's personal-root assumptions were replaced by that explicit environment variable. Reference-script outputs use the script directory, so historical frozen folders must not be used as new output folders. The current tested standalone commands are the package's `replay`, `revision-replay`, and `public-process` entry points, with the limits in the main README.

Anonymized aggregate outputs are provided in supplementary_data/ for full manuscript verification; raw minute-level waterworks SCADA files required by private re-segmentation scripts are available from the corresponding author upon reasonable request.


## Inner-split (E06) reference modules

`e06/` includes the original controlled-validation controller, complete model helper, model protocol and historical no-fit audit code as reference copies. Paths are package-relative; use run.py at the package root for standalone CLI execution. `source_portability_edits.json` records original and distributed hashes and exact edit categories; function/algorithm ASTs agree after excluding BASE and the execution guard. These are not advertised as byte-identical or standalone training programs. Supported `run.py e06-audit` works from the supplied aggregates and reconstructed tokens. `e06-reconstruct-splits` requires authorized original frozen inputs and verified original source, rebinds roots in memory, disables fitting/prediction and checks original membership hashes.
