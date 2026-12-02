# BVM 2027 analysis plan

## Data and scope

Evaluate the 12 frozen experiments in the inference registry (530 held-out
predictions and 406 out-of-fold predictions). The revised holdout contains 53
examinations from 51 patient keys, including 16 myeloma examinations from 14
patients. LumVBCanSeg case IDs serve as patient proxies. The holdout was used in
the original study. OOF is internal and descriptive, and fold-level predictions
share planning and preprocessing fitted on the corresponding complete training
dataset. Use the corrected split definitions and canonical examination aliases.

Reference statuses follow the released MM annotation table and documented
whole-spine evidence, supplemented by retrospective confirmation by the
original annotator for pathological and anatomical exclusions. Pathological
absence is absence of an evaluable target under the protocol. Preserve the
collapse/destruction and implant-associated categories. LumVBCanSeg L6 is
outside the annotation scope. Dataset912 cannot predict L6, even when the
test reference annotates it. The historical Lum-only model initialized the
subsequently manually corrected MM annotations, creating potential annotation
bias. Dataset912 is the primary quantitative baseline.

## Metrics and statistical analysis

Use native input geometry and corresponding native reference. Dice is twice
the intersection divided by the summed volumes. HD95 is the 95th percentile of
pooled bidirectional distances between voxel centers on the six-neighbour
erosion surfaces, in physical millimeters. The joint bounding box includes two
voxels of padding where available. Empty references or predictions give
undefined HD95 and annotated complete failures give Dice zero. Retain signed,
absolute and relative volume errors. Fail on missing files, inconsistent
reference metadata, invalid labels or incompatible geometry (absolute
tolerance 0.001 and relative tolerance 0.00001).

Primary analysis is on annotated L1–L5. Average levels within examination,
then examinations within patient, and give every patient equal weight. Report
descriptives with sample SD and percentile bootstrap confidence intervals
based on 10,000 patient resamples and seed 2027. Per-level and per-vertebra
summaries are descriptive. All formal contrasts use the held-out test data.

- Family A (2) compares Dataset911 Standard with ResEncL on the MM test.
- Family B (4) compares Dataset912 with Dataset911 within architecture on the
  MM test. This compares different training cohorts, normalisation statistics
  and output spaces. It does not isolate a causal effect of pathological data.
- Family C (2) compares Dataset911 Standard with ResEncL on LumVBCanSeg test.
  The corresponding LumVBCanSeg baseline comparisons are descriptive.

Match the same examination and level before averaging. Restrict paired HD95
to the shared finite subset and report excluded levels, exams and patients.
Use two-sided Wilcoxon signed-rank (zeros dropped, average ranks for ties)
and apply Holm correction within each prespecified family. Retain family
size when a test is undefined. Round patient differences to 12 decimal places
before ranking. Use exact Wilcoxon when there are no zeros or ties, otherwise
seeded SciPy sign permutation with up to 4,096 resamples. Report matched-pairs
rank-biserial correlation and paired patient bootstrap intervals. Positive
improvement is B−A for Dice and A−B for HD95. Report complete false negatives
alongside HD95. Report leave-one-patient-out estimates and raw p-values for
the MM contrasts without deleting outliers in the primary analysis.

## Secondary analyses

Use per-level reference overlap to identify localized detections, empty
prediction failures and failures of localization. Score correct absence and
undesired predictions separately by reason. Report L6 separately, and
identify disconnected same-label components with 18-connectivity, including
an unthresholded inventory and a 0.5 mL descriptive threshold. For cranial
false positives use 18-connectivity of all foreground, more than 2 mm above
reference L1 and at least 0.5 mL of cranial volume per component. Exclude cases
with no L1 reference from that denominator. These are pragmatic original
thresholds and do not establish which thoracic level is involved.

Report Dice <0.8 and <0.5 on the four crop models on MM holdout, with
examination-balanced patient failure rates and paired patient bootstrap
intervals. Report OOF failures separately. FOV analyses are exploratory.
Report all eight FOV combinations in their native evaluation domain and a
common-domain sensitivity analysis on the exact Dataset911 crop. Use only
orientation changes and integer voxel crops, validate reference equivalence,
and report cases without exact correspondence and volume outside the crop.
