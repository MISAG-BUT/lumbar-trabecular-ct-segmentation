# BVM 2027 evaluation results

These files contain the final results for *Deep Learning Segmentation of the
Lumbar Vertebral Trabecular Compartment in CT*. They cover the corrected
patient-grouped hold-out, the internal out-of-fold (OOF) analysis, the Lum-only
baseline and the field-of-view experiments. See the [experiment registry] and
[analysis plan] for exact model definitions and analysis rules.

## Tables

| File | Contents |
| --- | --- |
| `table1_main.csv` | Main Dice and HD95 summaries for the lumbar-cropped models on hold-out and OOF data. |
| `table2_baseline.csv` | Prespecified MM hold-out contrasts between Lum-only and Lum+MM within each architecture. |
| `table3_failures.csv` | Counts and rates at the analysis failure thresholds. |
| `table4_detection.csv` | Detection, localisation and reference-absence summaries. |
| `table4_L6_annotated.csv` | Level-specific results for the rare annotated L6 compartments. |
| `table4_cranial.csv` | Cranial false-positive component counts and volumes. |
| `table5_fov.csv` | Full-field-of-view and lumbar-crop comparisons in native input geometry. |
| `table5_common_crop.csv` | Sensitivity analysis restricted to a shared spatial extent. |

## Metrics and statistics

- `data/metrics_long.csv` contains one row per experiment, examination and
  vertebral level, with reference status, detection, Dice, HD95 and volume
  measurements.
- `data/patient_level_metrics.csv` contains patient-level means. The primary
  analysis averages annotated L1-L5 levels within examination, then averages
  examinations within patient and weights patients equally.
- `data/descriptive_statistics.csv` contains group summaries, sample standard
  deviations and percentile patient-bootstrap confidence intervals.
- `data/paired_wilcoxon.csv` reports two-sided paired Wilcoxon contrasts on the
  hold-out, with Holm correction within prespecified hypothesis families.
  Paired HD95 uses levels with finite values for both models.
- `data/leave_one_patient_out.csv` records the MM sensitivity analysis by
  omitted patient. `data/leave_one_patient_out_ranges.csv` summarizes the
  resulting effect and nominal p-value ranges.
- `data/qualitative_cases.csv` contains level-wise metrics for the selected
  qualitative cases.

The CSVs preserve the precision of the final evaluation export.
`configuration.json` records the evaluation commit, software versions and
bootstrap settings. Machine-specific data paths are omitted.

## Reproduce the manuscript boxplot

Follow the [figure instructions] to render the MM boxplot from the archived
patient-level summaries and paired tests. This uses the two CSV inputs under
`data/` and requires no new inference or evaluation.

[experiment registry]: ../scripts/inference/experiments.tsv
[analysis plan]: ../scripts/evaluation/ANALYSIS_PLAN.md
[figure instructions]: figures/README.md
