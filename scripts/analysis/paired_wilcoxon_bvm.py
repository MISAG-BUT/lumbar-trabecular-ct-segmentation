#!/usr/bin/env python3
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

DEFAULT_METRICS = Path(r"E:\nnUNet_v2_MAIN_FILE\nnUNet_results\predikt_bvm\evaluation\metrics_long.csv")
DEFAULT_OUTDIR = Path(r"E:\nnUNet_v2_MAIN_FILE\nnUNet_results\predikt_bvm\results_outputs")

def pick_col(df, names, required=True):
    lut = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in lut:
            return lut[n.lower()]
    if required:
        raise KeyError(f"Missing one of {names}. Available columns: {list(df.columns)}")
    return None

def norm_arch(x):
    s = str(x).lower()
    if "resenc" in s:
        return "ResEncL"
    if "nnunet" in s:
        return "nnU-Net"
    return str(x)

def norm_source(x):
    s = str(x).lower()
    if "myel" in s or s == "mm":
        return "MM"
    if "lum" in s:
        return "LumVBCanSeg"
    return str(x)

def holm(pvals):
    pvals = np.asarray(pvals, float)
    order = np.argsort(pvals)
    ranked = pvals[order]
    m = len(pvals)
    adj_ranked = np.empty(m)
    running = 0.0
    for i, p in enumerate(ranked):
        running = max(running, (m - i) * p)
        adj_ranked[i] = min(running, 1.0)
    out = np.empty(m)
    out[order] = adj_ranked
    return out

def rank_biserial(diff):
    diff = np.asarray(diff, float)
    diff = diff[np.isfinite(diff)]
    diff = diff[diff != 0]
    if len(diff) == 0:
        return np.nan
    ranks = pd.Series(np.abs(diff)).rank(method="average").to_numpy()
    wp = ranks[diff > 0].sum()
    wn = ranks[diff < 0].sum()
    return float((wp - wn) / (wp + wn))

def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    ap.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.metrics)
    if "train_dataset_id" in df:
        df = df[df["train_dataset_id"] != 912].copy()

    case_col = pick_col(df, ["case_id", "case", "scan_id"])
    arch_col = pick_col(df, ["architecture", "arch", "model"])
    source_col = pick_col(df, ["source", "cohort", "dataset_source", "dataset"])
    dice_col = pick_col(df, ["dice"])
    hd95_col = pick_col(df, ["hd95_mm", "hd95", "hausdorff95", "hausdorff_95"])
    split_col = pick_col(df, ["split", "data_split"], required=False)
    train_fov_col = pick_col(df, ["training_fov", "train_fov"], required=False)
    infer_fov_col = pick_col(df, ["inference_fov", "input_fov", "test_fov"], required=False)
    mode_col = pick_col(df, ["model_mode", "mode"], required=False)
    exp_col = pick_col(df, ["experiment", "prediction_folder", "pred_folder"], required=False)

    w = df.copy()
    w["_arch"] = w[arch_col].map(norm_arch)
    w["_source"] = w[source_col].map(norm_source)

    if split_col:
        s = w[split_col].astype(str).str.lower()
        w = w[s.str.contains("test") & ~s.str.contains("validation")]

    if train_fov_col:
        w = w[w[train_fov_col].astype(str).str.lower().str.contains("crop")]
    if infer_fov_col:
        w = w[w[infer_fov_col].astype(str).str.lower().str.contains("crop")]
    if mode_col:
        s = w[mode_col].astype(str).str.lower()
        if s.str.contains("cv5").any():
            w = w[s.str.contains("cv5")]
    if exp_col and not train_fov_col and not infer_fov_col:
        s = w[exp_col].astype(str).str.lower()
        mask = s.str.contains("911") & s.str.contains("cropinput") & s.str.contains("cv5")
        if mask.any():
            w = w[mask]

    w = w[w["_arch"].isin(["nnU-Net", "ResEncL"])]
    w = w[w["_source"].isin(["MM", "LumVBCanSeg"])]

    case_metrics = (
        w.groupby(["_source", case_col, "_arch"], as_index=False)
         .agg(Dice=(dice_col, "mean"), HD95=(hd95_col, "mean"))
         .rename(columns={"_source":"cohort", case_col:"case_id", "_arch":"model"})
    )

    paired_all = []
    results = []

    for cohort in ["MM", "LumVBCanSeg"]:
        sub = case_metrics[case_metrics["cohort"] == cohort]
        wide_d = sub.pivot(index="case_id", columns="model", values="Dice")
        wide_h = sub.pivot(index="case_id", columns="model", values="HD95")

        paired = pd.DataFrame(index=sorted(set(wide_d.index) | set(wide_h.index)))
        paired["cohort"] = cohort
        paired["case_id"] = paired.index
        for model in ["nnU-Net", "ResEncL"]:
            paired[f"Dice_{model}"] = wide_d[model] if model in wide_d.columns else np.nan
            paired[f"HD95_{model}"] = wide_h[model] if model in wide_h.columns else np.nan
        paired_all.append(paired.reset_index(drop=True))

        for metric, wide in [("Dice", wide_d), ("HD95", wide_h)]:
            pair = wide[["nnU-Net","ResEncL"]].dropna()
            a = pair["nnU-Net"].to_numpy(float)
            b = pair["ResEncL"].to_numpy(float)
            try:
                W, p = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox", method="auto")
            except ValueError:
                W, p = 0.0, 1.0
            diff = b - a
            results.append({
                "cohort": cohort,
                "metric": metric,
                "n_pairs": len(pair),
                "nnUNet_mean": np.mean(a),
                "nnUNet_median": np.median(a),
                "ResEncL_mean": np.mean(b),
                "ResEncL_median": np.median(b),
                "paired_diff_mean_ResEncL_minus_nnUNet": np.mean(diff),
                "paired_diff_median_ResEncL_minus_nnUNet": np.median(diff),
                "wilcoxon_W": W,
                "p_raw": p,
                "rank_biserial_ResEncL_minus_nnUNet": rank_biserial(diff),
            })

    paired_df = pd.concat(paired_all, ignore_index=True)
    res = pd.DataFrame(results)

    mm = res["cohort"].eq("MM")
    lv = res["cohort"].eq("LumVBCanSeg")
    res["p_holm_within_cohort"] = np.nan
    res.loc[mm, "p_holm_within_cohort"] = holm(res.loc[mm, "p_raw"].to_numpy())
    res.loc[lv, "p_holm_within_cohort"] = holm(res.loc[lv, "p_raw"].to_numpy())

    paired_df.to_csv(args.outdir / "paired_case_metrics.csv", index=False)
    res.to_csv(args.outdir / "wilcoxon_results.csv", index=False)
    res[mm].to_csv(args.outdir / "wilcoxon_results_primary_mm.csv", index=False)

    print("PRIMARY MM TEST SET")
    for _, r in res[mm].iterrows():
        print(f"{r['metric']}: n={int(r['n_pairs'])}, W={r['wilcoxon_W']:.3f}, "
              f"p_raw={fmt_p(r['p_raw'])}, p_Holm={fmt_p(r['p_holm_within_cohort'])}, "
              f"rank-biserial={r['rank_biserial_ResEncL_minus_nnUNet']:.3f}")
    print("\nSECONDARY LumVBCanSeg TEST SET")
    for _, r in res[lv].iterrows():
        print(f"{r['metric']}: n={int(r['n_pairs'])}, W={r['wilcoxon_W']:.3f}, "
              f"p_raw={fmt_p(r['p_raw'])}, p_Holm={fmt_p(r['p_holm_within_cohort'])}")

if __name__ == "__main__":
    main()
