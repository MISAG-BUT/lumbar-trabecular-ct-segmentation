"""Patient-weighted descriptives and preregistered paired contrasts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import stats

SEED = 2027
METRICS = ["dice", "hd95_mm", "signed_volume_error_ml", "absolute_volume_error_ml", "relative_volume_error"]
GROUP = ["experiment", "experiment_group", "train_dataset_id", "architecture",
         "training_fov", "inference_fov", "split", "source"]
PAIR = ["case_id", "patient_id", "vertebral_level"]


def primary(rows):
    return rows.loc[rows.vertebral_level.isin([f"L{i}" for i in range(1, 6)])
                    & rows.gt_present & rows.supported_label].copy()


def aggregate(rows, values, keys):
    exams = rows.groupby([*keys, "patient_id", "case_id"], observed=True)[values].mean()
    patients = exams.groupby([*keys, "patient_id"], observed=True)[values].mean()
    return exams.reset_index(), patients.reset_index()


def bootstrap(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    samples = np.random.default_rng(SEED).choice(values, size=(10000, len(values)))
    return tuple(np.quantile(samples.mean(axis=1), [.025, .975]))


def describe(rows, per_level=False):
    results = []
    grouping = [*GROUP, "vertebral_level"] if per_level else GROUP
    for key, group in primary(rows).groupby(grouping, observed=True):
        for metric in METRICS:
            defined = group.loc[np.isfinite(group[metric])]
            _, patients = aggregate(defined, [metric], [])
            lo, hi = bootstrap(patients[metric])
            for unit, vals in (("patient", patients[metric]), ("vertebra", defined[metric])):
                q1, median, q3 = vals.quantile([.25, .5, .75])
                results.append(dict(zip(grouping, key), metric=metric, unit=unit,
                                    n_patients=defined.patient_id.nunique(), n_exams=defined.case_id.nunique(),
                                    n_vertebrae=len(defined), n_potential_vertebrae=len(group),
                                    complete_fn=(group.detection_status == "complete_fn").sum(),
                                    mean=vals.mean(), sd=vals.std(), median=median, q1=q1, q3=q3, iqr=q3-q1,
                                    ci_low=lo if unit == "patient" else np.nan,
                                    ci_high=hi if unit == "patient" else np.nan))
    return pd.DataFrame(results)


def paired_levels(a, b, metric):
    joined = a.set_index(PAIR)[metric].to_frame("a").join(
        b.set_index(PAIR)[metric].rename("b"), how="outer", validate="one_to_one")
    if set(a.set_index(PAIR).index) != set(b.set_index(PAIR).index):
        raise ValueError("Contrast has mismatched reference levels")
    joined = joined.reset_index()
    return joined, joined.loc[np.isfinite(joined.a) & np.isfinite(joined.b)]


def effect(values, infer=True):
    values = np.asarray(values, dtype=float)
    nonzero = values[values != 0]
    ranks = stats.rankdata(abs(nonzero))
    correlation = float(np.sign(nonzero) @ ranks / ranks.sum()) if len(ranks) else 0.
    statistic, p, method = np.nan, np.nan, "descriptive_only"
    if not len(values):
        method = "no_paired_patients"
        correlation = np.nan
    elif infer and not len(nonzero):
        statistic, p, method = 0., 1., "all_differences_zero"
    elif infer:
        if len(nonzero) == len(values) and len(np.unique(abs(nonzero))) == len(values):
            method = "exact"
            algorithm = method
        else:
            method = "permutation_4096_seed_2027"
            algorithm = stats.PermutationMethod(n_resamples=4096, rng=np.random.default_rng(SEED))
        result = stats.wilcoxon(values, zero_method="wilcox", alternative="two-sided", method=algorithm)
        statistic, p = result.statistic, result.pvalue
    lo, hi = bootstrap(values)
    return dict(mean_difference=values.mean() if len(values) else np.nan,
                median_difference=np.median(values) if len(values) else np.nan,
                ci_low=lo, ci_high=hi, statistic=statistic, raw_p=p,
                rank_biserial=correlation, positive=(values > 0).sum(),
                negative=(values < 0).sum(), zero=(values == 0).sum(), p_method=method,
                scipy_version=scipy.__version__, zero_method="wilcox", alternative="two-sided")


def holm(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(np.where(np.isfinite(values), values, 1))
    sorted_p = np.where(np.isfinite(values[order]), values[order], 1)
    adjusted = np.empty(len(values), dtype=float)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(sorted_p * np.arange(len(values), 0, -1)))
    adjusted[~np.isfinite(values)] = np.nan
    return adjusted


def crop_model(dataset, arch):
    return f"pred_{dataset}_{arch}_cv5_cropInput"


def contrast_specs():
    standard, resenc = (crop_model(911, arch) for arch in ("nnunet", "resencL"))
    yield "A", "MM", standard, resenc
    for arch in ("nnunet", "resencL"):
        yield "B", "MM", crop_model(912, arch), crop_model(911, arch)
    yield "C", "LumVBCanSeg", standard, resenc
    for arch in ("nnunet", "resencL"):
        yield "descriptive", "LumVBCanSeg", crop_model(912, arch), crop_model(911, arch)


def contrasts(rows):
    rows = primary(rows.loc[rows.split == "test"])
    summary, sensitivity, pairs = [], [], []
    for family, cohort, model_a, model_b in contrast_specs():
        group = rows.loc[rows.source == cohort]
        a, b = [group.loc[group.experiment == model] for model in (model_a, model_b)]
        for metric in ("dice", "hd95_mm"):
            if a.empty or b.empty:
                raise ValueError(f"{cohort}: missing contrast inputs {model_a}, {model_b}")
            contrast_id = f"{cohort}_{model_a}_{model_b}_{metric}"
            all_levels, matched = paired_levels(a, b, metric)
            _, patients = aggregate(matched, ["a", "b"], [])
            delta = (patients.b - patients.a if metric == "dice" else patients.a - patients.b).round(12)
            missing = all_levels.loc[~(np.isfinite(all_levels.a) & np.isfinite(all_levels.b))]
            base = dict(contrast_id=contrast_id, hypothesis_family=family, cohort=cohort,
                        model_a=model_a, model_b=model_b, metric=metric)
            summary.append(dict(base, n_paired_patients=len(patients), n_paired_exams=matched.case_id.nunique(),
                                n_paired_vertebrae=len(matched), n_potential_vertebrae=len(all_levels),
                                n_undefined_vertebrae=len(missing), n_affected_exams=missing.case_id.nunique(),
                                n_affected_patients=missing.patient_id.nunique(),
                                n_complete_fn_a=(a.detection_status == "complete_fn").sum(),
                                n_complete_fn_b=(b.detection_status == "complete_fn").sum(),
                                paired_mean_a=patients.a.mean(), paired_mean_b=patients.b.mean(),
                                **effect(delta, family != "descriptive")))
            pairs.append(patients.assign(contrast_id=contrast_id, improvement=delta))
            if cohort == "MM":
                for index, patient in patients.patient_id.items():
                    sensitivity.append(dict(base, omitted_patient=patient, **effect(delta.drop(index))))
    results = pd.DataFrame(summary)
    for family in ("A", "B", "C"):
        index = results.index[results.hypothesis_family == family]
        results.loc[index, "holm_p"] = holm(results.loc[index, "raw_p"])
    return results, pd.DataFrame(sensitivity), pd.concat(pairs, ignore_index=True)


def write_statistics(rows, output):
    active = primary(rows)
    exams, patients = aggregate(active, METRICS, GROUP)
    descriptives = describe(rows)
    comparisons, sensitivity, pairs = contrasts(rows)
    tables = {"exam_level_metrics": exams, "patient_level_metrics": patients,
              "descriptive_statistics": descriptives, "per_vertebra_statistics": describe(rows, per_level=True),
              "paired_wilcoxon": comparisons,
              "paired_patient_values": pairs, "leave_one_patient_out": sensitivity,
              "leave_one_patient_out_ranges": sensitivity.groupby("contrast_id", as_index=False).agg(
                  min_effect=("mean_difference", "min"), max_effect=("mean_difference", "max"),
                  min_raw_p=("raw_p", "min"), max_raw_p=("raw_p", "max"))}
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_statistics(pd.read_csv(args.metrics), args.out_dir)


if __name__ == "__main__":
    main()
