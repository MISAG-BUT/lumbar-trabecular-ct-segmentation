# BVM 2027 evaluation

From the repository root with the project environment active, run:

    python scripts/analysis/make_bvm_results_final.py --raw-root /path/to/nnUNet_raw --pred-root /path/to/predikt_bvm_final --out-dir /path/to/BVM2027_evaluation_final

Use the directory containing the 12 experiment directories directly as
the prediction root. On Windows, pass the current raw data path explicitly
(e.g. a mapped network drive) and quote any path containing spaces.
Inputs are read-only. Choose an output outside the checkout; if the directory
already contains files, the runner creates a new timestamped subdirectory.

The runner calls the main evaluator for case inventory, geometry, reference
adjudication and long-form metrics. It then generates patient- and
examination-level results, paired contrasts, findings from detection and FOV
analyses, CSV and LaTeX tables, PDF figures and 300 dpi PNG figures. The
configuration, split definitions, run log, inventory and SHA-256 manifest
accompany the outputs. The run expects transferred artifacts that have
already passed the inference integrity audit.

See [the analysis plan](ANALYSIS_PLAN.md) for definitions, denominators,
reference provenance and the statistical interpretation. The small
reference exception table supplements the corrected split definitions. See
[the inference registry](../inference/experiments.tsv) for experiment names.

The quantitative Lum-only baseline uses the Dataset912 ensembles. To reproduce the
manuscript MM boxplot from the archived patient-level metrics and paired tests,
use a new, separate output directory. This mode does not run evaluation and
can overwrite the two figure files if the output directory already exists:

    python scripts/analysis/make_bvm_results_final.py --figures-from /path/to/BVM2027_evaluation_final --out-dir /path/to/boxplot_output

This reads `patient_level_metrics.csv` and `paired_wilcoxon.csv` and writes
`boxplots_main.png` and `boxplots_main.pdf`.

For standalone cranial false-positive inspection, pass the prediction
directory explicitly. The final evaluator calls the same analysis internally.

    uv run python scripts/analysis/check_cranial_false_positives.py --raw-root /path/to/nnUNet_raw --pred-root /path/to/predikt_bvm_final
