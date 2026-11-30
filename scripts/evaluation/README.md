# Windows evaluation update plan

This document records the compatibility audit and the planned revision. The
existing metric and analysis code has not been used to calculate revised
performance.

## Current inputs and outputs

- evaluate_bvm_predictions.py accepts the established test, cross-FOV and
  911 OOF names. It pairs full input with Dataset910 references, crop input
  with Dataset911 references, and 911 OOF with Dataset911 training references.
  It reads dataset_cases.csv and qc_missing_labels.csv from Dataset911 by
  default. The primary downstream input is evaluation/metrics_long.csv.
  Other CSVs contain metric and absence summaries. The metadata identifies
  annotated L6, and the current missing-label table reports missing usual
  labels. Confirm their clinical reasons separately.
- Dice is computed per vertebral label. HD95 is the 95th percentile of the
  pooled bidirectional surface distances in physical millimeters, using the
  union bounding box with a two-voxel margin. A completely missed annotated
  compartment gets Dice zero and undefined HD95. The current evaluator
  enumerates available predictions and warns on affine mismatch. The revised
  analysis must require complete manifests and matching geometry.
- evaluate_historical_baseline.py emits baseline_metrics_long.csv from the
  original Lum-only predictions and corrected MM references. The historical
  model initialized those references. Its results are descriptive annotation
  provenance and must remain separate from the newly trained Dataset912.
- paired_wilcoxon_bvm.py reads metrics_long.csv, pairs by examination, filters
  out Dataset912 and calculates paired signed-rank tests, rank-biserial
  effects and Holm correction. It needs patient aggregation and explicit
  baseline contrasts.
- make_bvm_results_final.py and make_bvm_results.py consume metrics_long.csv
  and the historical baseline CSV and produce tables and figures. They
  exclude Dataset912, and the final script includes original p-values and
  pooled OOF/test failure denominators. Replace those selections and
  literals before publishing revised results.
- check_cranial_false_positives.py independently reads prediction and raw
  folders. Its current thresholds are 2 mm above the reference superior L1
  boundary and a 0.5 mL component cutoff. Keep both for comparability and
  document how missing L1 is handled.

## Planned update

1. Verify every published experiment manifest on receipt, enforce the exact
   registry and expected cases, then fail on missing cases, duplicate rows,
   identity or affine mismatches. Preserve source dataset and input FOV as
   separate variables. Keep OOF internal and descriptive.
2. Predefine L1–L5 as primary. Report L6 separately with explicit states for
   present/annotated, absent anatomically, destroyed, and unknown or
   incomplete annotation. Resolve these states using the curated anatomy and
   pathology metadata. An empty mask alone does not establish the state.
3. Keep the existing Dice, HD95 and segmentation volume calculations.
   For annotated FN, retain Dice 0 and HD95 missing. Report omission counts
   and reasons by cohort and method. For paired HD95, aggregate matched
   evaluable levels and report the resulting denominator. Include a
   separately specified sensitivity analysis for complete FN, without
   choosing a penalty from test outcomes.
4. Predefine the hypothesis families for Dataset911 versus Dataset912 within
   each architecture and for any secondary architecture comparisons. Pair
   on the same test input within each cohort. Aggregate vertebra levels
   within examination and examinations within canonical patient. Report the
   number of patients, paired differences, signed-rank tests where suitable,
   rank-biserial effects, seeded paired patient bootstrap intervals, and Holm
   correction within the defined families. Use patient-level resampling and
   retain all of each sampled patient's examinations. Analyze extreme
   observations with a transparent leave-one-patient-out sensitivity analysis.
5. Predefine component connectivity and an overlap-based object matching rule
   with a one-to-one assignment. Report unmatched GT and predictions
   separately from Dice thresholds, and report detections against clinically
   destroyed compartments separately. Preserve existing cranial FP thresholds
   alongside object-level and volume-error summaries.
6. Report the original four train-FOV/input-FOV conditions per architecture
   with GT on the matching input grid. Compare training variants within each
   input FOV. For extent sensitivity, compare on the common crop grid, using
   exact orientation and slicing when the grids allow it. Report outside-crop
   detections and errors separately because the common-grid view excludes
   them. A difference in HD95 across FOVs can reflect evaluation extent or
   distant false positives as well as segmentation quality.
7. Generate tables and figures from the revised patient-level analysis and
   keep vertebra-level summaries descriptive. Disclose the historical
   annotation initialization and the previously evaluated hold-out. Avoid
   inferring equivalence from a non-significant test.

Windows analysis uses nibabel, NumPy, SciPy, pandas and Matplotlib. Audit the
locked versions before running the revised analysis. Use explicit --raw-root
and --pred-root arguments rather than the historical machine defaults.

For the current Windows raw copy, set the explicit input root before evaluation:

    $env:nnUNet_raw = 'Z:\Michal_Nohel\nnUNet_v2_MAIN_FILE\nnUNet_raw'

The raw-root command-line argument overrides the environment. Prediction and
report destinations remain independently configurable.
