#!/usr/bin/env python3
"""
QC analysis for cranial false-positive segmentation above the reference L1.

Purpose
-------
Distinguish two different error types without requiring a whole-spine label map:

1) Cranial oversegmentation:
   a predicted component is connected to the main prediction that overlaps GT L1
   and simply extends above the superior GT L1 boundary.

2) Disconnected cranial component:
   a predicted component lies cranial to GT L1 and is disconnected from the
   prediction overlapping GT L1. This is a stronger candidate for a wrong-level
   false detection (e.g. a thoracic vertebra segmented as a lumbar level).

The script scans nnU-Net prediction folders used by evaluate_bvm_predictions.py,
compares each prediction with GT, and writes detailed and summary CSV files.

Important
---------
This does NOT identify whether a disconnected cranial component corresponds
specifically to Th12 or Th11. It only states that it is a disconnected predicted
component cranial to GT L1.

Default paths match the BVM project layout used in the previous evaluation.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import label as cc_label, generate_binary_structure, find_objects


DEFAULT_PRED_ROOT = Path(r"E:\nnUNet_v2_MAIN_FILE\nnUNet_results\predikt_bvm")
DEFAULT_RAW_ROOT = Path(os.environ.get("nnUNet_raw", "nnUNet_raw"))

DATASET_910 = "Dataset910_LumbarTrabecularSeg_FullFOV"
DATASET_911 = "Dataset911_LumbarTrabecularSeg_LumbarCrop"

LABEL_NAMES = {
    1: "L1",
    2: "L2",
    3: "L3",
    4: "L4",
    5: "L5",
    6: "L6",
}

TEST_RE = re.compile(
    r"^pred_(?P<train_ds>910|911|912)_(?P<arch>nnunet|resencL)_"
    r"(?P<mode>cv5|foldall)_(?P<input_fov>crop|full)Input$"
)

OOF_RE = re.compile(
    r"^pred_(?P<train_ds>910|911)_(?P<arch>nnunet|resencL)_cv5_oofValidation$"
)


def parse_experiment(folder: Path):
    name = folder.name

    m = TEST_RE.match(name)
    if m:
        d = m.groupdict()
        training_fov = "full" if d["train_ds"] == "910" else "crop"
        return {
            "experiment": name,
            "split": "test",
            "architecture": d["arch"],
            "training_fov": training_fov,
            "inference_fov": d["input_fov"],
            "model_mode": d["mode"],
            "train_dataset_id": int(d["train_ds"]),
        }

    m = OOF_RE.match(name)
    if m:
        d = m.groupdict()
        training_fov = "full" if d["train_ds"] == "910" else "crop"
        return {
            "experiment": name,
            "split": "validation_oof",
            "architecture": d["arch"],
            "training_fov": training_fov,
            "inference_fov": training_fov,
            "model_mode": "oof_cv5",
            "train_dataset_id": int(d["train_ds"]),
        }

    return None


def gt_dir_for(exp, raw_root: Path) -> Path:
    if exp["split"] == "validation_oof":
        dataset = DATASET_910 if exp["train_dataset_id"] == 910 else DATASET_911
        return raw_root / dataset / "labelsTr"

    if exp["inference_fov"] == "full":
        return raw_root / DATASET_910 / "labelsTs"

    return raw_root / DATASET_911 / "labelsTs"


def source_from_case(case_id: str) -> str:
    return "MM" if case_id.lower().startswith("myel_") else "LumVBCanSeg"


def load_seg(path: Path):
    img = nib.load(str(path))
    arr = np.asanyarray(img.dataobj)
    if not np.issubdtype(arr.dtype, np.integer):
        arr = np.rint(arr).astype(np.int16)
    else:
        arr = arr.astype(np.int16, copy=False)

    zooms = tuple(float(x) for x in img.header.get_zooms()[:3])
    voxel_volume_ml = float(np.prod(zooms)) / 1000.0
    return img, arr, voxel_volume_ml


def compare_geometry(gt_img, pred_img, case_id, experiment):
    if gt_img.shape != pred_img.shape:
        raise ValueError(
            f"{experiment} / {case_id}: shape mismatch "
            f"GT={gt_img.shape}, prediction={pred_img.shape}"
        )

    if not np.allclose(gt_img.affine, pred_img.affine, atol=1e-3, rtol=1e-5):
        raise ValueError(
            f"{experiment} / {case_id}: affine mismatch. "
            "This QC requires prediction and GT to share physical geometry."
        )


def world_z_for_voxels(voxel_indices: np.ndarray, affine: np.ndarray) -> np.ndarray:
    if voxel_indices.size == 0:
        return np.empty(0, dtype=float)

    xyz1 = np.c_[voxel_indices.astype(float), np.ones(len(voxel_indices))]
    world = xyz1 @ affine.T
    return world[:, 2]


def component_label_info(pred, mask):
    values, counts = np.unique(pred[mask], return_counts=True)
    keep = values != 0
    values = values[keep]
    counts = counts[keep]

    if len(values) == 0:
        return "", "", 0

    dominant_idx = int(np.argmax(counts))
    dominant_value = int(values[dominant_idx])
    dominant_name = LABEL_NAMES.get(dominant_value, str(dominant_value))

    counts_text = ";".join(
        f"{LABEL_NAMES.get(int(v), str(int(v)))}:{int(c)}"
        for v, c in zip(values, counts)
    )
    return dominant_name, counts_text, dominant_value


def analyze_case(
    gt_path: Path,
    pred_path: Path,
    exp: dict,
    min_component_ml: float,
    cranial_margin_mm: float,
):
    case_id = pred_path.name[:-7]

    gt_img, gt, voxel_volume_ml = load_seg(gt_path)
    pred_img, pred, _ = load_seg(pred_path)
    compare_geometry(gt_img, pred_img, case_id, exp["experiment"])

    return analyze_arrays(gt, pred, gt_img.affine, voxel_volume_ml, case_id, exp,
                          min_component_ml, cranial_margin_mm)


def analyze_arrays(gt, pred, affine, voxel_volume_ml, case_id, exp,
                   min_component_ml=0.5, cranial_margin_mm=2.0):
    gt_l1_mask = gt == 1
    gt_l1_idx = np.argwhere(gt_l1_mask)

    if gt_l1_idx.size == 0:
        return [], {
            **exp,
            "case_id": case_id,
            "source": source_from_case(case_id),
            "status": "no_gt_L1",
            "n_pred_components_total": np.nan,
            "n_components_overlapping_gt_L1": np.nan,
            "n_cranial_overseg_components_ge_threshold": np.nan,
            "n_disconnected_cranial_components_ge_threshold": np.nan,
            "disconnected_cranial_volume_ml": np.nan,
            "max_disconnected_cranial_distance_mm": np.nan,
        }

    gt_l1_z = world_z_for_voxels(gt_l1_idx, affine)
    superior_l1_z = float(gt_l1_z.max())

    pred_fg = pred > 0
    if not np.any(pred_fg):
        return [], {
            **exp,
            "case_id": case_id,
            "source": source_from_case(case_id),
            "status": "no_prediction",
            "n_pred_components_total": 0,
            "n_components_overlapping_gt_L1": 0,
            "n_cranial_overseg_components_ge_threshold": 0,
            "n_disconnected_cranial_components_ge_threshold": 0,
            "disconnected_cranial_volume_ml": 0.0,
            "max_disconnected_cranial_distance_mm": 0.0,
        }

    structure = generate_binary_structure(3, 2)  # 18-connectivity
    bounds = tuple(slice(indices[0], indices[-1] + 1)
                   for axis in range(3)
                   for indices in [np.flatnonzero(pred_fg.any(axis=tuple(a for a in range(3) if a != axis)))])
    pred_cc, n_pred_cc = cc_label(pred_fg[bounds], structure=structure)
    pred, gt_l1_mask = pred[bounds], gt_l1_mask[bounds]

    component_rows = []
    n_overlap_gt_l1 = 0
    n_overseg_flagged = 0
    n_disconnected_flagged = 0
    disconnected_volume_ml = 0.0
    max_disconnected_distance = 0.0

    for component_id, region in enumerate(find_objects(pred_cc), 1):
        comp_mask = pred_cc[region] == component_id
        offset = [a.start + b.start for a, b in zip(bounds, region)]
        comp_idx = np.argwhere(comp_mask) + offset
        comp_z = world_z_for_voxels(comp_idx, affine)

        overlaps_gt_l1 = bool(np.any(comp_mask & gt_l1_mask[region]))
        if overlaps_gt_l1:
            n_overlap_gt_l1 += 1

        cranial_sel = comp_z > (superior_l1_z + cranial_margin_mm)
        n_cranial_voxels = int(np.count_nonzero(cranial_sel))
        cranial_volume_ml = float(n_cranial_voxels * voxel_volume_ml)

        if n_cranial_voxels > 0:
            cranial_z = comp_z[cranial_sel]
            cranial_max_distance = float(cranial_z.max() - superior_l1_z)
            cranial_centroid_distance = float(cranial_z.mean() - superior_l1_z)
        else:
            cranial_max_distance = 0.0
            cranial_centroid_distance = 0.0

        dominant_name, counts_text, dominant_value = component_label_info(pred[region], comp_mask)
        comp_volume_ml = float(comp_mask.sum() * voxel_volume_ml)

        if n_cranial_voxels == 0:
            classification = "non_cranial_component"
        elif overlaps_gt_l1:
            classification = "cranial_oversegmentation"
        else:
            classification = "disconnected_cranial_component"

        flagged = cranial_volume_ml >= min_component_ml

        if classification == "cranial_oversegmentation" and flagged:
            n_overseg_flagged += 1

        if classification == "disconnected_cranial_component" and flagged:
            n_disconnected_flagged += 1
            disconnected_volume_ml += cranial_volume_ml
            max_disconnected_distance = max(
                max_disconnected_distance, cranial_max_distance
            )

        component_rows.append(
            {
                **exp,
                "case_id": case_id,
                "source": source_from_case(case_id),
                "component_id": component_id,
                "classification": classification,
                "overlaps_gt_L1": overlaps_gt_l1,
                "component_volume_ml": comp_volume_ml,
                "cranial_voxels": n_cranial_voxels,
                "cranial_volume_ml": cranial_volume_ml,
                "above_threshold": bool(flagged and n_cranial_voxels > 0),
                "dominant_predicted_label": dominant_name,
                "predicted_label_counts": counts_text,
                "superior_L1_world_z_mm": superior_l1_z,
                "cranial_centroid_distance_mm": cranial_centroid_distance,
                "cranial_max_distance_mm": cranial_max_distance,
            }
        )

    case_summary = {
        **exp,
        "case_id": case_id,
        "source": source_from_case(case_id),
        "status": "ok",
        "n_pred_components_total": int(n_pred_cc),
        "n_components_overlapping_gt_L1": int(n_overlap_gt_l1),
        "n_cranial_overseg_components_ge_threshold": int(n_overseg_flagged),
        "n_disconnected_cranial_components_ge_threshold": int(n_disconnected_flagged),
        "disconnected_cranial_volume_ml": float(disconnected_volume_ml),
        "max_disconnected_cranial_distance_mm": float(max_disconnected_distance),
    }

    return component_rows, case_summary


def build_experiment_summary(case_df: pd.DataFrame, min_component_ml: float):
    ok = case_df[case_df["status"].isin(["ok", "no_prediction"])].copy()

    if ok.empty:
        return pd.DataFrame()

    group_cols = [
        "experiment",
        "split",
        "architecture",
        "training_fov",
        "inference_fov",
        "model_mode",
        "source",
    ]

    rows = []
    for keys, g in ok.groupby(group_cols, dropna=False):
        d = dict(zip(group_cols, keys))

        overseg_case = g["n_cranial_overseg_components_ge_threshold"] > 0
        disconnected_case = g["n_disconnected_cranial_components_ge_threshold"] > 0

        rows.append(
            {
                **d,
                "n_cases": len(g),
                "cases_with_cranial_oversegmentation_ge_threshold": int(overseg_case.sum()),
                "rate_cranial_oversegmentation": float(overseg_case.mean()),
                "cases_with_disconnected_cranial_component_ge_threshold": int(disconnected_case.sum()),
                "rate_disconnected_cranial_component": float(disconnected_case.mean()),
                "total_disconnected_cranial_volume_ml": float(g["disconnected_cranial_volume_ml"].sum()),
                "max_disconnected_cranial_distance_mm": float(g["max_disconnected_cranial_distance_mm"].max()),
                "component_threshold_ml": min_component_ml,
            }
        )

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pred-root",
        type=Path,
        default=DEFAULT_PRED_ROOT,
        help=f"Prediction root (default: {DEFAULT_PRED_ROOT})",
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=DEFAULT_RAW_ROOT,
        help=f"nnUNet_raw root (default: {DEFAULT_RAW_ROOT})",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: <pred-root>/cranial_fp_qc)",
    )
    parser.add_argument(
        "--min-component-ml",
        type=float,
        default=0.5,
        help=(
            "Minimum CRANIAL portion volume for flagging an error "
            "(default: 0.5 mL)"
        ),
    )
    parser.add_argument(
        "--cranial-margin-mm",
        type=float,
        default=2.0,
        help=(
            "Required distance above the superior GT L1 boundary before a voxel "
            "is considered cranial (default: 2 mm)"
        ),
    )

    args = parser.parse_args()

    pred_root = args.pred_root
    raw_root = args.raw_root
    out_dir = args.out_dir or pred_root / "cranial_fp_qc"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not pred_root.is_dir():
        raise FileNotFoundError(f"Prediction root does not exist: {pred_root}")

    folders = sorted(p for p in pred_root.iterdir() if p.is_dir())
    recognized = [(p, parse_experiment(p)) for p in folders]
    recognized = [(p, e) for p, e in recognized if e is not None]

    if not recognized:
        raise RuntimeError(f"No recognized experiment folders found in {pred_root}")

    print("Recognized experiments:")
    for folder, exp in recognized:
        n = len(list(folder.glob("*.nii.gz")))
        print(
            f"  {folder.name:48s} n={n:3d} "
            f"{exp['split']:14s} train={exp['training_fov']:4s} "
            f"input={exp['inference_fov']:4s}"
        )

    component_rows = []
    case_rows = []

    for folder, exp in recognized:
        gt_dir = gt_dir_for(exp, raw_root)

        if not gt_dir.is_dir():
            raise FileNotFoundError(f"GT directory does not exist: {gt_dir}")

        print(f"\nAnalyzing {folder.name} ...")

        for pred_path in sorted(folder.glob("*.nii.gz")):
            case_id = pred_path.name[:-7]
            gt_path = gt_dir / f"{case_id}.nii.gz"

            if not gt_path.is_file():
                raise FileNotFoundError(
                    f"Missing GT for {folder.name} / {case_id}: {gt_path}"
                )

            comp, case = analyze_case(
                gt_path=gt_path,
                pred_path=pred_path,
                exp=exp,
                min_component_ml=args.min_component_ml,
                cranial_margin_mm=args.cranial_margin_mm,
            )

            component_rows.extend(comp)
            case_rows.append(case)

    component_df = pd.DataFrame(component_rows)
    case_df = pd.DataFrame(case_rows)
    summary_df = build_experiment_summary(case_df, args.min_component_ml)

    component_path = out_dir / "cranial_components_classified.csv"
    case_path = out_dir / "cranial_case_summary_v2.csv"
    summary_path = out_dir / "cranial_experiment_summary_v2.csv"
    disconnected_path = out_dir / "disconnected_cranial_components_flagged.csv"
    overseg_path = out_dir / "cranial_oversegmentation_flagged.csv"

    component_df.to_csv(component_path, index=False)
    case_df.to_csv(case_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    if component_df.empty:
        disconnected_df = component_df.copy()
        overseg_df = component_df.copy()
    else:
        disconnected_df = component_df[
            (component_df["classification"] == "disconnected_cranial_component")
            & (component_df["above_threshold"] == True)
        ].copy()

        overseg_df = component_df[
            (component_df["classification"] == "cranial_oversegmentation")
            & (component_df["above_threshold"] == True)
        ].copy()

        if not disconnected_df.empty:
            disconnected_df = disconnected_df.sort_values(
                ["cranial_volume_ml", "cranial_max_distance_mm"],
                ascending=[False, False],
            )

        if not overseg_df.empty:
            overseg_df = overseg_df.sort_values(
                ["cranial_volume_ml", "cranial_max_distance_mm"],
                ascending=[False, False],
            )

    disconnected_df.to_csv(disconnected_path, index=False)
    overseg_df.to_csv(overseg_path, index=False)

    print("\nDone.")
    print(f"  Classified components:              {component_path}")
    print(f"  Per-case summary:                   {case_path}")
    print(f"  Experiment summary:                 {summary_path}")
    print(f"  Disconnected cranial components:    {disconnected_path}")
    print(f"  Cranial oversegmentation components:{overseg_path}")

    print("\nKey result:")
    print(
        f"  Disconnected cranial components >= {args.min_component_ml:.2f} mL "
        f"and > {args.cranial_margin_mm:.1f} mm above GT L1: "
        f"{len(disconnected_df)}"
    )

    if not disconnected_df.empty:
        cols = [
            "experiment",
            "case_id",
            "source",
            "dominant_predicted_label",
            "cranial_volume_ml",
            "cranial_centroid_distance_mm",
            "cranial_max_distance_mm",
        ]
        print(disconnected_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
