"""Evaluate the frozen BVM registry against adjudicated reference levels."""

import argparse
import csv
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure, label
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "inference"), str(HERE.parent / "analysis")]
from validate_bvm_inference import (
    DATASETS, PREDICTION_METADATA, experiments, expected_cases, inventory, load_assignments, require_exact,
)
from check_cranial_false_positives import analyze_arrays

TOLERANCE = dict(atol=1e-3, rtol=1e-5)
STRUCTURE = generate_binary_structure(3, 2)
DEFINITIONS = HERE.parent / "data_preparation" / "definitions"
def dice_score(gt: np.ndarray, pred: np.ndarray) -> float:
    gt_sum = int(gt.sum())
    pred_sum = int(pred.sum())
    if gt_sum + pred_sum == 0:
        return np.nan
    inter = int(np.logical_and(gt, pred).sum())
    return 2.0 * inter / (gt_sum + pred_sum)


def surface(mask: np.ndarray) -> np.ndarray:
    structure = generate_binary_structure(mask.ndim, 1)
    eroded = binary_erosion(mask, structure=structure, border_value=0)
    return np.logical_xor(mask, eroded)


def _joint_bbox(gt: np.ndarray, pred: np.ndarray, margin_vox: int = 2):
    """Return a tight joint bounding box around GT and prediction.

    Cropping to the union bounding box does not change nearest-surface
    distances between GT and prediction, while greatly reducing the size
    of the arrays used by the Euclidean distance transform.
    """
    union = np.logical_or(gt, pred)
    if not union.any():
        return tuple(slice(0, 0) for _ in gt.shape)
    slices = []
    for axis, size in enumerate(gt.shape):
        present = np.flatnonzero(union.any(axis=tuple(i for i in range(union.ndim) if i != axis)))
        slices.append(slice(max(0, present[0] - margin_vox),
                            min(size, present[-1] + 1 + margin_vox)))
    return tuple(slices)


def hd95_mm(gt: np.ndarray, pred: np.ndarray, spacing) -> float:
    if not gt.any() or not pred.any():
        return np.nan
    box = _joint_bbox(gt, pred, margin_vox=2)
    gt_surface, pred_surface = surface(gt[box]), surface(pred[box])
    if gt_surface.size > 3_000_000:
        # Exact nearest neighbours avoid dense distance maps for distant components.
        a = np.argwhere(gt_surface) * spacing
        b = np.argwhere(pred_surface) * spacing
        distances = np.concatenate([cKDTree(b).query(a)[0], cKDTree(a).query(b)[0]])
    else:
        to_pred = distance_transform_edt(~pred_surface, sampling=spacing)[gt_surface]
        to_gt = distance_transform_edt(~gt_surface, sampling=spacing)[pred_surface]
        distances = np.concatenate([to_pred, to_gt])
    return float(np.percentile(distances, 95))


def compare_geometry(gt_img, pred_img, context):
    if (gt_img.shape != pred_img.shape
            or not np.allclose(gt_img.affine, pred_img.affine, **TOLERANCE)
            or not np.allclose(gt_img.header.get_zooms(), pred_img.header.get_zooms(), **TOLERANCE)):
        raise ValueError(f"{context}: incompatible shape, affine or spacing")


def load_mask(path, allowed):
    image = nib.load(path)
    data = np.asarray(image.dataobj)
    if (data.ndim != 3 or not np.isfinite(image.affine).all()
            or np.linalg.matrix_rank(image.affine[:3, :3]) != 3):
        raise ValueError(f"{path}: invalid image geometry")
    spacing = np.asarray(image.header.get_zooms())
    if not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError(f"{path}: invalid spacing")
    if data.dtype.kind not in "biu":
        for plane in np.moveaxis(data, 2, 0):
            if not np.all(np.isfinite(plane) & (np.floor(plane) == plane)):
                raise ValueError(f"{path}: nonfinite or fractional label")
    if data.min() < 0 or data.max() > allowed:
        raise ValueError(f"{path}: labels outside 0–{allowed}")
    return image, data.astype(np.uint8, copy=False)


def reference_metadata(records):
    with (DEFINITIONS / "reference_exceptions.csv").open(newline="", encoding="utf-8") as stream:
        exceptions = {}
        for row in csv.DictReader(stream):
            case = row["case_id"]
            key = case, int(row["vertebral_level"][1:])
            if (key in exceptions or records[case]["source"] != "Myeloma"
                    or row["patient_id"] != records[case]["patient_id"]):
                raise ValueError(f"Invalid reference override: {key}")
            exceptions[key] = (row["reference_status"], row["absence_reason"], row["evidence_source"])
    return exceptions


def reference_state(case, level, record, exceptions):
    if (case, level) in exceptions:
        return exceptions[case, level]
    if level <= 5:
        return "annotated", "", "reference_annotation"
    if record["source"] == "Myeloma":
        return "anatomically_absent", "no_L6", "released_annotation_table_and_whole_spine"
    return "not_evaluable", "L6_outside_annotation_scope", "LumVBCanSeg_annotation_scope"


def detection(gt, pred, inter, reference, supported):
    if not supported:
        return "unsupported_label"
    if reference == "not_evaluable":
        return "not_evaluable"
    if gt:
        return "localized" if inter else ("localization_failure" if pred else "complete_fn")
    if reference == "pathological_absence":
        return "undesired_prediction" if pred else "correct_absence"
    return "false_positive_level" if pred else "correct_absence"


def component_rows(pred, gt, context, voxel_ml):
    if not pred.any():
        return []
    box = _joint_bbox(pred, pred, 0)
    components, n = label(pred[box], structure=STRUCTURE)
    volumes = np.bincount(components.ravel(), minlength=n + 1)
    overlapping = set(components[gt[box]]) - {0}
    return [dict(context, component_id=i, overlaps_reference=i in overlapping,
                 component_volume_ml=volumes[i] * voxel_ml)
            for i in range(1, n + 1)]


def measure(gt, pred, image, base, states, max_label, with_components=True):
    rows, components = [], []
    spacing = image.header.get_zooms()
    voxel_ml = abs(np.linalg.det(image.affine[:3, :3])) / 1000
    box = _joint_bbox(gt != 0, pred != 0, 0)
    gt, pred = gt[box], pred[box]
    for level, (reference, reason, evidence) in states.items():
        g, p = gt == level, pred == level
        ng, npred = int(g.sum()), int(p.sum())
        inter = int(np.count_nonzero(g & p))
        if bool(ng) != (reference == "annotated"):
            raise ValueError(f"{base['case_id']} L{level}: reference disagrees with adjudication")
        supported = level <= max_label
        evaluable = supported and bool(ng)
        context = dict(base, vertebral_level=f"L{level}", reference_status=reference,
                       absence_reason=reason, evidence_source=evidence, supported_label=supported)
        rows.append(dict(context, gt_present=bool(ng), pred_present=bool(npred),
                         dice=(2 * inter / (ng + npred) if supported and reference != "not_evaluable"
                               and (ng + npred) else np.nan),
                         hd95_mm=hd95_mm(g, p, spacing) if evaluable and npred else np.nan,
                         hd95_status=("unsupported_label" if not supported else
                                      "reference_absent" if not ng else "complete_fn" if not npred else "defined"),
                         gt_volume_ml=ng * voxel_ml, pred_volume_ml=npred * voxel_ml,
                         intersection_volume_ml=inter * voxel_ml,
                         signed_volume_error_ml=(npred - ng) * voxel_ml,
                         absolute_volume_error_ml=abs(npred - ng) * voxel_ml,
                         relative_volume_error=(npred - ng) / ng if ng else np.nan,
                         detection_status=detection(ng, npred, inter, reference, supported)))
        if with_components:
            components.extend(component_rows(p, g, context, voxel_ml))
    return rows, components


def common_crop(full_img, full, crop_img):
    orientation = nib.orientations.ornt_transform(nib.io_orientation(full_img.affine),
                                                  nib.io_orientation(crop_img.affine))
    reoriented = nib.orientations.apply_orientation(full, orientation)
    affine = full_img.affine @ nib.orientations.inv_ornt_aff(orientation, full.shape)
    transform = np.linalg.solve(affine, crop_img.affine)
    offset = np.rint(transform[:3, 3]).astype(int)
    end = offset + crop_img.shape
    if (not np.allclose(transform[:3, :3], np.eye(3), **TOLERANCE)
            or not np.allclose(transform[:3, 3], offset, atol=1e-3, rtol=0)
            or np.any(offset < 0) or np.any(end > reoriented.shape)):
        raise ValueError("No exact orientation and integer crop correspondence")
    box = tuple(slice(a, b) for a, b in zip(offset, end))
    return reoriented[box]


def evaluate(raw, predictions, output):
    registry = experiments()
    records = {r["case_id"]: r for r in load_assignments()}
    exceptions = reference_metadata(records)
    require_exact({p.name for p in predictions.glob("pred_*") if p.is_dir()}, set(registry), str(predictions))
    selections = {}
    references = {}
    for exp, (group, trained, arch, source) in registry.items():
        split = "train" if group == "oof" else "test"
        cases = expected_cases(source, split)
        folder = predictions / exp
        inventory(folder, cases, ".nii.gz", PREDICTION_METADATA | {"SHA256SUMS", "inference_report.json"})
        files = {case: folder / f"{case}.nii.gz" for case in cases}
        for case, path in files.items():
            selections.setdefault((split, case), []).append((exp, trained, arch, source, group, path))
            references[source, split] = cases
    for (source, split), cases in references.items():
        folder = raw / DATASETS[source] / ("labelsTr" if split == "train" else "labelsTs")
        inventory(folder, cases, ".nii.gz")
    metrics, components, crop, crop_status, cranial, cranial_cases = [], [], [], [], [], []
    for index, ((split, case), jobs) in enumerate(sorted(selections.items()), 1):
        record = records[case]
        states = {i: reference_state(case, i, record, exceptions) for i in range(1, 7)}
        refs = {source: load_mask(raw / DATASETS[source] /
                                 ("labelsTr" if split == "train" else "labelsTs") / f"{case}.nii.gz", 6)
                for source in {job[3] for job in jobs}}
        common = False
        if split == "test" and record["source"] == "Myeloma" and {"910", "911"} <= refs.keys():
            full_img, full = refs["910"]
            crop_img, gt_crop = refs["911"]
            try:
                if not np.array_equal(common_crop(full_img, full, crop_img), gt_crop):
                    raise ValueError("Projected full reference differs from crop reference")
                common = True
                crop_status.append(dict(case_id=case, status="matched", reason=""))
            except ValueError as exc:
                crop_status.append(dict(case_id=case, status="excluded", reason=str(exc)))
        for exp, trained, arch, source, group, path in jobs:
            image, gt = refs[source]
            max_label = 5 if trained == "912" else 6
            pred_img, pred = load_mask(path, max_label)
            compare_geometry(image, pred_img, exp + "/" + case)
            base = dict(experiment=exp, experiment_group=group, train_dataset_id=int(trained),
                        architecture=arch, training_fov="full" if trained == "910" else "crop",
                        inference_fov="full" if source == "910" else "crop",
                        split="validation_oof" if split == "train" else split,
                        source="MM" if record["source"] == "Myeloma" else record["source"],
                        case_id=case, patient_id=record["patient_id"])
            rows, comps = measure(gt, pred, image, base, states, max_label)
            metrics.extend(rows)
            components.extend(comps)
            cr, cr_case = analyze_arrays(gt, pred, image.affine, abs(np.linalg.det(image.affine[:3, :3])) / 1000,
                                        case, dict(base))
            cranial.extend(cr)
            cranial_cases.append(cr_case)
            if common and trained != "912":
                restricted = common_crop(image, pred, crop_img) if source == "910" else pred
                outside = (np.count_nonzero(pred) - np.count_nonzero(restricted)) * abs(np.linalg.det(image.affine[:3, :3])) / 1000
                crop_rows, _ = measure(gt_crop, restricted, crop_img, base, states, max_label, False)
                for row in crop_rows:
                    row["outside_crop_foreground_ml"] = outside if source == "910" else np.nan
                crop.extend(crop_rows)
        if index % 10 == 0 or index == len(selections):
            print(f"Validated and evaluated {index}/{len(selections)}: {case}", flush=True)
    for name, rows in (("metrics_long", metrics), ("label_components", components),
                       ("common_crop_metrics", crop), ("common_crop_validation", crop_status),
                       ("cranial_components", cranial), ("cranial_cases", cranial_cases)):
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False)
    return {"experiments": len(registry), "segmentations": sum(map(len, selections.values())),
            "geometry_and_inventory": "passed", "common_crop_matched": sum(r["status"] == "matched" for r in crop_status)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("raw-root", "pred-root", "out-dir"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(evaluate(args.raw_root, args.pred_root, args.out_dir))


if __name__ == "__main__":
    main()
