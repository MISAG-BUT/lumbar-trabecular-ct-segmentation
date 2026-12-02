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

The historical baseline evaluator and older make_bvm_results.py are retained
for provenance. The revised tables and figures come from
make_bvm_results_final.py.
