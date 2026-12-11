# BVM 2027 evaluation

For published tables and figure reproduction, see the
[results guide](../../results/README.md). To evaluate your own reproduction
of the study, run from the repository root with the locked environment.
Replace the quoted path placeholders with your paths.

```bash
uv run --locked python scripts/analysis/make_bvm_results_final.py --raw-root "RAW_ROOT" --pred-root "PREDICTION_ROOT" --out-dir "EVALUATION_OUTPUT"
```

`PREDICTION_ROOT` must directly contain the 12 prediction directories named
in the [experiment registry](../inference/experiments.tsv). Verify prediction
integrity before evaluating. Inputs are read-only. Choose an output outside
the checkout. The runner creates a timestamped subdirectory if the specified
output already contains files.

The evaluator checks case coverage, geometry and reference status, then
exports level, examination and patient metrics, paired comparisons, detection
and FOV results, CSV and LaTeX tables, PDF figures and 300 dpi PNG figures.
It records the configuration, split definitions, run log, inventory and
SHA-256 checksums. See the [analysis plan](ANALYSIS_PLAN.md) for denominators,
reference exceptions, statistical methods and limitations.

### Standalone cranial false-positive inspection

```bash
uv run --locked python scripts/analysis/check_cranial_false_positives.py --raw-root "RAW_ROOT" --pred-root "PREDICTION_ROOT"
```

The final evaluator uses the same cranial analysis internally.
