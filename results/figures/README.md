# Reproduce the MM manuscript boxplot

From the repository root with the project environment available, run:

```bash
uv run python scripts/analysis/make_bvm_results_final.py --figures-from results/data --out-dir results/figures
```

The renderer reads `patient_level_metrics.csv` and `paired_wilcoxon.csv` from
`results/data/` and writes `boxplots_main.png` and `4092-boxplots_main.pdf` here.
The manuscript PDF uses embedded TrueType fonts. Git ignores both generated
files. Rerunning the command replaces them. The command needs no images,
model weights, predictions or reevaluation.
