# Reproduce the MM manuscript boxplot

From the repository root with the project environment available, run:

```bash
uv run python scripts/analysis/make_bvm_results_final.py --figures-from results/data --out-dir results/figures
```

The renderer reads `patient_level_metrics.csv` and `paired_wilcoxon.csv` from
`results/data/` and writes `boxplots_main.png` and `boxplots_main.pdf` here.
Git ignores the generated figures. Rerunning the command replaces both output
files. The command needs no images, model weights, predictions or reevaluation.
