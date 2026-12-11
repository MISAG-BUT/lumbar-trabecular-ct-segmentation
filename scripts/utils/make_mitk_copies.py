#!/usr/bin/env python3
"""Create separate NIfTI copies for visualization in MITK only.

Original source files and voxel values are preserved. Unifying qform and
sform can remove shear from the affine and change spatial geometry.
Geometry deviations are recorded in geometry_audit.csv.
The output copies are unsuitable for quantitative evaluation.
"""

import argparse
import csv
from itertools import product
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk

PREDICTIONS = {
    "911_nnunet": "pred_911_nnunet_cv5_cropInput",
    "911_resencL": "pred_911_resencL_cv5_cropInput",
    "912_nnunet": "pred_912_nnunet_cv5_cropInput",
    "912_resencL": "pred_912_resencL_cv5_cropInput",
}
TOLERANCE = dict(atol=1e-3, rtol=1e-5)


def direction_error(affine):
    vectors = affine[:3, :3]
    unit = vectors / np.linalg.norm(vectors, axis=0)
    return float(np.max(np.abs(unit.T @ unit - np.eye(3))))


def corner_shift(original, corrected, shape):
    corners = np.array(list(product(*[(0, size - 1) for size in shape])))
    mapped = nib.affines.apply_affine(original, corners)
    target = nib.affines.apply_affine(corrected, corners)
    return float(np.linalg.norm(mapped - target, axis=1).max())


def read_original_header(path):
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    try:
        reader.ReadImageInformation()
    except RuntimeError as err:
        return str(err).strip().replace("\n", " ")
    return ""


def make_mitk_copy(image, destination, affine, is_mask):
    # Keep stored voxel values and intensity scaling. Use one qform-representable
    # transform for both forms, so the sform cannot retain shear stripped by qform.
    proxy = image.dataobj
    data = proxy.get_unscaled()
    header = image.header.copy()
    out = nib.Nifti1Image(data, affine, header=header)
    out.header.set_slope_inter(proxy.slope, proxy.inter)
    out.set_qform(affine, code=1, strip_shears=False)
    out.set_sform(affine, code=1)
    nib.save(out, destination)
    saved = nib.load(destination)
    saved_proxy = saved.dataobj
    if (saved.shape != image.shape or saved.get_data_dtype() != image.get_data_dtype()
            or (saved_proxy.slope, saved_proxy.inter) != (proxy.slope, proxy.inter)
            or not np.array_equal(saved_proxy.get_unscaled(), data, equal_nan=True)):
        raise ValueError(f"{destination}: changed voxel data, datatype or intensity scaling")
    for transform, code in (saved.get_qform(coded=True), saved.get_sform(coded=True)):
        if code != 1 or not np.allclose(transform, affine, atol=1e-5, rtol=0):
            raise ValueError(f"{destination}: unexpected output qform or sform")

    check = sitk.ReadImage(str(destination))
    if is_mask:
        restored = sitk.GetArrayViewFromImage(check)
        if not np.array_equal(restored, np.asarray(proxy).transpose(2, 1, 0)):
            raise ValueError(f"{destination}: changed mask voxels")
    return (check.GetSize(), check.GetSpacing(), check.GetOrigin(), check.GetDirection()), saved.affine


def prepare(raw, predictions, output, priority):
    images = {p.name[:-12]: p for p in (raw / "imagesTs").glob("*_0000.nii.gz")}
    sources = {"reference": raw / "labelsTs", **{k: predictions / v for k, v in PREDICTIONS.items()}}
    if not images or set(priority) - images.keys():
        raise ValueError("Missing test CTs or priority cases")
    for role, directory in sources.items():
        observed = {p.name[:-7] for p in directory.glob("*.nii.gz")}
        if observed != images.keys():
            raise ValueError(f"{role}: CT and masks have different case inventories")
    if any(output.resolve().is_relative_to(root.resolve()) for root in (raw, predictions, *sources.values(), raw / "imagesTs")):
        raise ValueError("Output must be separate from input data")
    output.mkdir(parents=True, exist_ok=False)
    order = list(dict.fromkeys([*priority, *sorted(images)]))
    fields = ("case_id", "role", "direction_error", "qform_error", "sform_error",
              "qform_code", "sform_code", "max_corner_shift_mm", "original_itk_error")
    with (output / "geometry_audit.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, case in enumerate(order, 1):
            paths = {"ct": images[case], **{k: d / f"{case}.nii.gz" for k, d in sources.items()}}
            ct = nib.load(paths["ct"])
            if len(ct.shape) != 3 or not np.isfinite(ct.affine).all() or np.linalg.det(ct.affine[:3, :3]) == 0:
                raise ValueError(f"{case}: expected a 3D CT with a finite, invertible affine")
            # Use a common qform-representable CT affine. This can remove shear
            # from the header, but does not resample or reorder the voxels.
            header = ct.header.copy()
            header.set_qform(ct.affine, code=1)
            affine = header.get_qform()
            folder = output / case
            folder.mkdir()
            rows = []
            for role, path in paths.items():
                image = ct if role == "ct" else nib.load(path)
                if image.shape != ct.shape or not np.allclose(image.affine, ct.affine, **TOLERANCE):
                    raise ValueError(f"{case}/{role}: input geometry differs from the CT")
                destination = folder / f"{path.name[:-7]}_{role}_MITK.nii.gz"
                geometry, saved_affine = make_mitk_copy(image, destination, affine, is_mask=role != "ct")
                if role == "ct":
                    ct_geometry = geometry
                elif geometry[0] != ct_geometry[0] or not all(
                        np.allclose(a, b, atol=1e-5, rtol=0) for a, b in zip(geometry[1:], ct_geometry[1:])):
                    raise ValueError(f"{case}/{role}: output geometry differs from the CT")
                qform, qcode = image.get_qform(coded=True)
                sform, scode = image.get_sform(coded=True)
                rows.append(dict(case_id=case, role=role, direction_error=direction_error(image.affine),
                                 qform_code=qcode, sform_code=scode,
                                 qform_error=direction_error(qform) if qcode else "",
                                 sform_error=direction_error(sform) if scode else "",
                                 max_corner_shift_mm=corner_shift(image.affine, saved_affine, image.shape),
                                 original_itk_error=read_original_header(path)))
            writer.writerows(rows)
            stream.flush()
            print(f"{index}/{len(order)}: {case}, 6 verified copies", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="Dataset911 directory")
    parser.add_argument("--predictions", type=Path, required=True, help="directory containing the four crop-input prediction folders")
    parser.add_argument("--output", type=Path, required=True, help="new directory outside the input trees")
    parser.add_argument("--priority", nargs="*", default=[], help="case IDs to process first; all cases are copied")
    args = parser.parse_args()
    prepare(args.raw, args.predictions, args.output, args.priority)


if __name__ == "__main__":
    main()
