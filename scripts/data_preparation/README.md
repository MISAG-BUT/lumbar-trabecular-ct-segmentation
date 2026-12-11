# Prepare the study datasets

Use separate raw, preprocessed and model output roots with dataset IDs
910?912 available. Source CT and masks can be read-only.

## Source layouts

- **LumVBCanSeg:** the Task908 directory with paired `<case>.nii.gz` and
  `<case>_seg.nii.gz` files.
- **MM DICOM:** the TCIA collection root. The scanner walks nested folders
  and selects conventional CT using the `_konv` series description or a
  series UID from the optional TCIA image-data TSV. Pass `--metadata TSV`
  to the diagnosis and extraction commands if needed. The TSV must identify
  the acquisition inventory with Patient ID and Conventional CT Series
  Instance UID columns.
- **MM NIfTI:** a flat CT directory with `<case>_konv.nii.gz` files.
  Mask directories may be nested. Trabecular and whole-spine masks must end
  in `_trabecular_spine_segmentation.nii.gz` and `_spine_segmentation.nii.gz`,
  respectively. If CT and expert masks are already aligned, use them directly
  for the dataset creation steps.

The [alias map](definitions/examination_aliases.json) normalises MM case IDs
to the study definitions. Input collections are indexed independently and
reject duplicate canonical cases. Derived intermediates retain the source
basename. The nnU-Net raw data use canonical case IDs. Preparation metadata
records source file names, series UIDs and crop provenance. The two
identifier conventions and representative nested layouts are covered by
synthetic tests. Verify the inventory of your source release before use.

## Prepare raw data and folds

Run from the repository root with the locked environment. Replace the quoted
path placeholders with your paths. The first three commands diagnose and
prepare MM CT and masks when starting from DICOM and source masks.

```bash
uv run --locked python scripts/data_preparation/diagnose_dataset.py --source "DICOM_ROOT"
uv run --locked python scripts/data_preparation/extract_conventional_ct.py --source "DICOM_ROOT" --output "MM_CT"
uv run --locked python scripts/data_preparation/copy_segmentations.py --ct-root "MM_CT" --trabecular-root "EXPERT_TRABECULAR" --spine-root "WHOLE_SPINE" --output "ALIGNED"
uv run --locked python scripts/data_preparation/create_dataset910_for_nnUNet.py --raw-root "RAW_ROOT" --lum-root "LUM_TASK908" --mm-ct-root "MM_CT" --trabecular-root "ALIGNED"
uv run --locked python scripts/data_preparation/create_dataset911_from_dataset910.py --raw-root "RAW_ROOT" --spine-root "ALIGNED"
uv run --locked python scripts/data_preparation/create_dataset912_lum_only.py --raw-root "RAW_ROOT"
uv run --locked python scripts/data_preparation/create_patient_level_splits_910_911.py --raw-root "RAW_ROOT" --preprocessed-root "PREPROCESSED_ROOT" --datasets 910 911 912
```

For transport, replace the last command with the version below. It writes
the fold files to the raw dataset directories.

```bash
uv run --locked python scripts/data_preparation/create_patient_level_splits_910_911.py --raw-root "RAW_ROOT" --transport-only --datasets 910 911 912
```

Transfer the complete raw directories. Copy each dataset's
`splits_final.json` into its matching preprocessing directory before
training. If a split already exists there, verify that it matches the
transport copy before using it. See the [training guide](../training/README.md).

## Input geometry

Dataset910 retains the original acquisition FOV. Dataset911 reorients MM
images and masks to RAS and keeps all slices from the inferior end through
the most superior slice containing T10. It keeps the full in-plane extent.
CT, trabecular masks and the whole-spine mask use the same slice bounds.
Preparation rejects crops that remove any annotated trabecular voxel.
`crop_parameters.csv` records the exclusive stop index and original and
retained slice counts. LumVBCanSeg images retain their original extent.

## Cohorts and labels

Datasets 910 and 911 share the [train/hold-out assignment](definitions/train_test_split.json)
and [five folds](definitions/splits_final.json), with 203 training and 53
hold-out examinations. Dataset912 uses the 148 LumVBCanSeg training cases
from these folds and copies all 53 Dataset911 hold-out image/mask pairs
byte for byte. Dataset912 trains on L1?L5. Hold-out references retain L6
for separate analysis. Primary paired comparisons use annotated L1?L5.

Run the compatibility tests from the repository root:

```bash
uv run --locked python -m unittest discover -s tests -v
```
