"""Run BVM evaluation and generate publication tables and figures."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from evaluate_bvm_predictions import DEFINITIONS, evaluate
from paired_wilcoxon_bvm import bootstrap, crop_model, describe, primary, write_statistics

MODELS = [crop_model(dataset, arch) for arch in ("nnunet", "resencL") for dataset in (912, 911)]
NAMES = ["912 Standard", "911 Standard", "912 ResEncL", "911 ResEncL"]
COLORS = ["#76a8cc", "#185985", "#e7a36d", "#a44a16"]
LABELS = {"dice": "Dice", "hd95_mm": "HD95 (mm)"}


def table(output, name, data, columns=None):
    data.to_csv(output / f"{name}.csv", index=False)
    display = data if columns is None else data[columns]
    display.to_latex(output / f"{name}.tex", index=False, escape=True, float_format="%.4g", na_rep="--")


def failure_results(rows, output):
    selected = primary(rows)
    selected = selected.loc[(selected.source == "MM") &
                            (selected.experiment.isin(MODELS) | (selected.split == "validation_oof"))]
    summary, effects = [], []
    for threshold in (.8, .5):
        rates = selected.assign(failed=selected.dice < threshold)
        for key, group in rates.groupby(["experiment", "split"], observed=True):
            failed = group.loc[group.failed]
            summary.append(dict(experiment=key[0], split=key[1], threshold=threshold, n_vertebrae=len(group),
                                n_exams=group.case_id.nunique(), n_patients=group.patient_id.nunique(),
                                failed_vertebrae=len(failed), percent_failed=100*group.failed.mean(),
                                affected_exams=failed.case_id.nunique(), affected_patients=failed.patient_id.nunique(),
                                complete_fn=(group.detection_status == "complete_fn").sum(),
                                localization_failures=(group.detection_status == "localization_failure").sum()))
        patient_rates = (rates.loc[rates.split == "test"]
                         .groupby(["experiment", "patient_id", "case_id"]).failed.mean()
                         .groupby(level=[0, 1]).mean().unstack(0))
        for arch in ("nnunet", "resencL"):
            diff = patient_rates[crop_model(912, arch)] - patient_rates[crop_model(911, arch)]
            lo, hi = bootstrap(diff)
            effects.append(dict(architecture=arch, threshold=threshold, n_patients=diff.count(),
                                improvement=diff.mean(), ci_low=lo, ci_high=hi))
    failures = pd.DataFrame(summary)
    pd.DataFrame(effects).to_csv(output / "paired_failure_rates.csv", index=False)
    failures.loc[failures.split == "validation_oof"].to_csv(output / "oof_failure_analysis.csv", index=False)
    return failures.loc[failures.split == "test"]


def detection_results(rows):
    results = []
    for keys, group in rows.groupby(["experiment", "split", "source"], observed=True):
        base = dict(zip(["experiment", "split", "source"], keys))
        absence = group.loc[group.reference_status.isin(["pathological_absence", "anatomically_absent"])
                            & group.supported_label & (group.vertebral_level != "L6")]
        categories = [("L1-L5_detection", primary(group)),
                      ("pathological_absence", absence.loc[absence.reference_status == "pathological_absence"]),
                      ("anatomically_absent_L1-L5", absence.loc[absence.reference_status == "anatomically_absent"])]
        categories.extend((reason, sub) for reason, sub in absence.loc[
            absence.reference_status == "pathological_absence"].groupby("absence_reason"))
        for category, sub in categories:
            if sub.empty:
                continue
            counts = sub.detection_status.value_counts()
            unwanted = sub.loc[sub.detection_status.isin(["undesired_prediction", "false_positive_level"])]
            annotated = category == "L1-L5_detection"
            results.append(dict(base, category=category, n_levels=len(sub), n_exams=sub.case_id.nunique(),
                                n_patients=sub.patient_id.nunique(), localized=counts.get("localized", 0),
                                sensitivity=counts.get("localized", 0)/len(sub) if annotated else np.nan,
                                complete_fn=counts.get("complete_fn", 0),
                                localization_failures=counts.get("localization_failure", 0),
                                correct_absence=counts.get("correct_absence", 0),
                                undesired_or_fp=len(unwanted), undesired_volume_ml=unwanted.pred_volume_ml.sum()))
    return pd.DataFrame(results)


def derived_outputs(rows, output):
    detection_table = detection_results(rows)
    l6 = rows.loc[rows.vertebral_level == "L6"]
    l6.to_csv(output / "L6_all_levels.csv", index=False)
    table(output, "table4_L6_annotated", l6.loc[l6.gt_present],
          ["experiment", "split", "case_id", "detection_status", "dice", "hd95_mm", "gt_volume_ml", "pred_volume_ml"])
    table(output, "table4_detection", detection_table,
          ["experiment", "split", "source", "category", "n_levels", "localized", "complete_fn",
           "localization_failures", "correct_absence", "undesired_or_fp", "undesired_volume_ml"])
    comp = read_table(output / "label_components.csv")
    if not comp.empty:
        comp = comp.assign(volume_ge_0_5_ml=comp.component_volume_ml >= .5)
        (comp.groupby(["experiment", "split", "source", "overlaps_reference", "volume_ge_0_5_ml"])
         .component_volume_ml.agg(["size", "sum"]).to_csv(output / "label_component_summary.csv"))
    cranial = read_table(output / "cranial_components.csv")
    cases = read_table(output / "cranial_cases.csv")
    cranial_summary = []
    for keys, group in cases.groupby(["experiment", "split", "source"]):
        base = dict(zip(["experiment", "split", "source"], keys))
        selected = (cranial.loc[(cranial.experiment == keys[0]) & (cranial.source == keys[2])
                                & cranial.above_threshold] if not cranial.empty else cranial)
        for classification in ("cranial_oversegmentation", "disconnected_cranial_component"):
            flagged = selected.loc[selected.classification == classification] if not selected.empty else selected
            cranial_summary.append(dict(base, classification=classification, n_exams=len(group),
                                        n_evaluable_exams=(group.status != "no_gt_L1").sum(),
                                        affected_exams=flagged.case_id.nunique() if len(flagged) else 0,
                                        affected_patients=flagged.patient_id.nunique() if len(flagged) else 0,
                                        n_components=len(flagged),
                                        cranial_volume_ml=flagged.cranial_volume_ml.sum() if len(flagged) else 0,
                                        dominant_labels="; ".join(flagged.dominant_predicted_label.value_counts().index)
                                        if len(flagged) else ""))
    table(output, "table4_cranial", pd.DataFrame(cranial_summary))
    extremes = primary(rows)
    ranked = []
    for _, group in extremes.groupby(["experiment", "split", "source"]):
        ranked.append(group.nlargest(10, "hd95_mm").dropna(subset=["hd95_mm"]).assign(extreme="highest_hd95"))
        ranked.append(group.nsmallest(10, "dice").assign(extreme="lowest_dice"))
    pd.concat(ranked).to_csv(output / "extreme_values.csv", index=False)
    rows.loc[rows.case_id.isin(["Myel_003", "Myel_063", "Myel_021"])].to_csv(output / "qualitative_cases.csv", index=False)


def read_table(path):
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def save_figure(output, name, fig):
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figures(output, patients, comparisons, failures, fov):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    rng = np.random.default_rng(2027)
    for metric, ax in zip(LABELS, axes):
        labels = []
        for i, (model, name, color) in enumerate(zip(MODELS, NAMES, COLORS)):
            vals = patients.loc[(patients.source == "MM") & (patients.experiment == model), metric]
            defined = vals.dropna()
            ax.scatter(i+rng.uniform(-.13, .13, len(defined)), defined, c=color, alpha=.75)
            labels.append(f"{name}\n{vals.isna().sum()} undefined" if metric == "hd95_mm" else name)
        ax.set_xticks(range(len(labels)), labels, rotation=20, ha="right")
        ax.set_ylabel(LABELS[metric])
    axes[0].set_ylim(-.02, 1.02)
    save_figure(output, "figure1_baseline", fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for metric, ax in zip(LABELS, axes):
        rows = comparisons.loc[(comparisons.metric == metric) & (comparisons.hypothesis_family != "descriptive")]
        y = np.arange(len(rows))
        ax.hlines(y, rows.ci_low, rows.ci_high, color="#185985")
        ax.scatter(rows.mean_difference, y, color="#185985")
        ax.axvline(0, color="grey", linestyle="--")
        ax.set_yticks(y, [f"{r.cohort}: {r.model_a.split('_')[1]} {r.model_a.split('_')[2]} → "
                          f"{r.model_b.split('_')[1]} {r.model_b.split('_')[2]}" for r in rows.itertuples()])
        ax.set_xlabel(f"{LABELS[metric]} improvement for model B")
    save_figure(output, "figure2_paired_effects", fig)
    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    for i, (model, color) in enumerate(zip(MODELS, COLORS)):
        for j, threshold in enumerate((.8, .5)):
            item = failures.loc[(failures.experiment == model) & (failures.threshold == threshold)].iloc[0]
            ax.bar(i+(j-.5)*.32, item.percent_failed, width=.29, color=color, hatch="//" if j else "",
                   label=f"Dice < {threshold}" if i == 0 else None)
    ax.set_xticks(range(len(NAMES)), NAMES)
    ax.set_ylabel("Failed compartments (%)")
    ax.legend()
    save_figure(output, "figure3_failures", fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for metric, ax in zip(LABELS, axes):
        values = fov.loc[fov.metric == metric]
        y = np.arange(len(values))
        ax.hlines(y, values.ci_low, values.ci_high, color="#185985")
        ax.scatter(values["mean"], y, color="#185985")
        ax.set_yticks(y, [f"{r.architecture} {r.training_fov} → {r.inference_fov}" for r in values.itertuples()])
        ax.set_xlabel(LABELS[metric])
    save_figure(output, "figure4_fov", fig)


def generate(output):
    rows = pd.read_csv(output / "metrics_long.csv")
    stats = write_statistics(rows, output)
    desc = stats["descriptive_statistics"]
    comparisons = stats["paired_wilcoxon"]
    main = desc.loc[(desc.unit == "patient") & desc.metric.isin(LABELS)]
    display = ["split", "source", "architecture", "metric", "n_patients", "n_exams", "n_vertebrae",
               "mean", "sd", "median", "iqr", "ci_low", "ci_high", "complete_fn"]
    table(output, "table1_main", main.loc[(main.train_dataset_id == 911) &
                                          main.experiment_group.isin(["main", "oof"])].sort_values("split"), display)
    baseline = comparisons.loc[comparisons.hypothesis_family == "B"]
    table(output, "table2_baseline", baseline,
          ["model_a", "model_b", "metric", "n_paired_patients", "paired_mean_a", "paired_mean_b",
           "mean_difference", "ci_low", "ci_high", "rank_biserial", "holm_p"])
    main.loc[main.experiment.isin(MODELS)].to_csv(output / "baseline_descriptives.csv", index=False)
    comparisons.loc[comparisons.hypothesis_family == "descriptive"].to_csv(output / "baseline_lum_paired.csv", index=False)
    failures = failure_results(rows, output)
    table(output, "table3_failures", failures)
    derived_outputs(rows, output)
    fov = main.loc[(main.source == "MM") & main.experiment_group.isin(["main", "cross"])]
    table(output, "table5_fov", fov, ["training_fov", "inference_fov", *display])
    common = read_table(output / "common_crop_metrics.csv")
    if not common.empty:
        common_desc = describe(common)
        table(output, "table5_common_crop", common_desc.loc[(common_desc.unit == "patient") &
                                                            common_desc.metric.isin(LABELS)],
              ["training_fov", "inference_fov", *display])
        common[["experiment", "case_id", "patient_id", "outside_crop_foreground_ml"]].drop_duplicates().dropna().to_csv(
            output / "outside_crop_foreground.csv", index=False)
    figures(output, stats["patient_level_metrics"], comparisons, failures, fov)


def run(raw, predictions, output):
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        output /= datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
        output.mkdir()
    print(f"Output directory: {output}", flush=True)
    with (output / "run.log").open("w", encoding="utf-8") as log:
        class Tee:
            def write(self, message):
                sys.__stdout__.write(message)
                log.write(message)

            def flush(self):
                sys.__stdout__.flush()
                log.flush()
        with redirect_stdout(Tee()), redirect_stderr(Tee()):
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=DEFINITIONS, text=True).strip()
            config = dict(git_commit=commit, raw_root=str(raw), prediction_root=str(predictions),
                          python=sys.version, bootstrap_seed=2027, bootstrap_replicates=10000,
                          versions={key: importlib.metadata.version(key)
                                    for key in ("numpy", "scipy", "nibabel", "matplotlib", "pandas", "jinja2")})
            (output / "configuration.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
            for name in ("train_test_split.json", "splits_final.json", "examination_aliases.json", "reference_exceptions.csv"):
                shutil.copyfile(DEFINITIONS / name, output / name)
            shutil.copyfile(DEFINITIONS.parents[1] / "inference" / "experiments.tsv", output / "experiments.tsv")
            result = evaluate(raw, predictions, output)
            (output / "validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(result, flush=True)
            generate(output)
            print("Evaluation and publication outputs complete.", flush=True)
    inventory = sorted([f.name for f in output.iterdir()] + ["SHA256SUMS", "output_inventory.txt"])
    (output / "output_inventory.txt").write_text("\n".join(inventory) + "\n", encoding="utf-8", newline="\n")
    with (output / "SHA256SUMS").open("w", encoding="utf-8", newline="\n") as manifest:
        for name in inventory:
            if name != "SHA256SUMS":
                with (output / name).open("rb") as stream:
                    digest = hashlib.sha256()
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                manifest.write(f"{digest.hexdigest()}  {name}\n")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("raw-root", "pred-root", "out-dir"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    args = parser.parse_args()
    run(args.raw_root, args.pred_root, args.out_dir)


if __name__ == "__main__":
    main()
