# Reproduce the corrected datasets

Use fresh working directories for this revision. The input roots can be read-only.
Keep the original training artifacts and reference splits in a separate archive.
Confirm that IDs 910, 911, and (if preparing the baseline) 912 are available across
the intended raw, preprocessed, and results roots.

## Source layouts

- **LumVBCanSeg:** the Task908 directory with paired <case>.nii.gz and
  <case>_seg.nii.gz files.
- **TCIA DICOM:** the collection root. The scanner walks nested folders, selects
  conventional CT by the _konv series description or a matching SeriesInstanceUID
  in the optional TCIA image-data TSV, and checks for duplicate examinations.
  When the description does not name an examination, the scanner uses examination
  folders and DICOM identifiers, with the TSV available for UID-based resolution.
  Use an image-data TSV with Patient ID and Conventional CT Series Instance UID
  columns if your export lacks conventional series descriptions or examination
  names. Use metadata describing the exact acquisition inventory.
- **MM NIfTI:** a flat CT directory with <case>_konv.nii.gz files. The trabecular
  and whole-spine roots can contain nested directories. Files must end in
  _trabecular_spine_segmentation.nii.gz and _spine_segmentation.nii.gz.
- **Sources already aligned:** supply prepared CT and expert masks directly to
  Dataset910 and Dataset911. Otherwise run extraction and alignment first.

The [alias map](definitions/examination_aliases.json) maps Myel_081 to
Myel_052_c. Myel_052_a, Myel_052_b and Myel_052_c share patient Myel_052.
Each resource collection is indexed independently, so a legacy CT can match a
corrected mask and vice versa. Two entries for the same canonical examination
within one collection are an error. Derived intermediates keep the source
basename. Raw nnU-Net files use the canonical examination ID. CT provenance
records the source ID and series UID. The prepared split and QC metadata record
the source CT and mask names, and the crop report records the source spine mask.

The released Myel_081 convention is supported. The Myel_052_c convention and
representative nested directory structures are covered by fixtures. Compatibility
with the actual upcoming TCIA release remains to be verified when it is available.

## Commands

Run from the repository root. Set the shell variables to absolute paths:

```bash
prep=scripts/data_preparation
# Optional when starting with DICOM. Add --metadata "$TCIA_IMAGE_DATA_TSV" as needed.
uv run python "$prep/diagnose_dataset.py" --source "$DICOM_ROOT"
uv run python "$prep/extract_conventional_ct.py" --source "$DICOM_ROOT" --output "$MM_CT"
uv run python "$prep/copy_segmentations.py" --ct-root "$MM_CT" \
  --trabecular-root "$EXPERT_TRABECULAR" --spine-root "$WHOLE_SPINE" --output "$ALIGNED"
# Use ALIGNED for both mask roots after alignment, or your verified aligned mask roots.
uv run python "$prep/create_dataset910_for_nnUNet.py" --raw-root "$nnUNet_raw" \
  --lum-root "$LUM_TASK908" --mm-ct-root "$MM_CT" --trabecular-root "$ALIGNED"
uv run python "$prep/create_dataset911_from_dataset910.py" --raw-root "$nnUNet_raw" \
  --spine-root "$ALIGNED"
uv run python "$prep/create_dataset912_lum_only.py" --raw-root "$nnUNet_raw"
uv run python "$prep/create_patient_level_splits_910_911.py" --raw-root "$nnUNet_raw" \
  --preprocessed-root "$nnUNet_preprocessed" --datasets 910 911 912
```

For a transfer to another machine, use the following command in place of the
last command above. It writes only to the raw dataset directories:

    uv run python scripts/data_preparation/create_patient_level_splits_910_911.py --raw-root "$nnUNet_raw" --transport-only --datasets 910 911 912

Transfer the complete raw directories. On the training machine, copy each
dataset's splits_final.json from its raw directory to the same dataset name under
nnUNet_preprocessed before running nnUNetv2_train. Confirm that the files match.
If a destination split already exists, compare it with the transport copy before
using the dataset. Preserve the raw copies as the reference for the run.

The [train/test manifest](definitions/train_test_split.json) and [CV folds](definitions/splits_final.json)
are the corrected definitions derived from the original archived assignments. The
only change is the reassignment and renaming of the corrected examination.
Dataset910 and Dataset911 have 203 training and 53 hold-out cases. Dataset911
retains the full caudal and in-plane extent. It requests a **20 mm cranial margin**
above the superior T10 boundary by default. The crop uses the physical RAS
slice spacing, rounds up to a whole slice and clips to the acquired CT extent.
The same slice bounds apply to CT, trabecular masks and the whole-spine mask
used for crop QC. Preparation fails if any annotated trabecular voxel would be
discarded. Use the optional --cranial-margin-mm argument to override the default.
The crop_parameters.csv report records requested and retained margins in mm and
slices, whether the margin was clipped, and the final exclusive stop index.
LumVBCanSeg images are copied without cropping.

The original BVM submission used 0 mm in the executed Dataset911 crop setting,
despite a 20 mm description in the script. The 20 mm default is a methodological
change for the revision. Dataset912 has 148 training cases, uses the LumVBCanSeg
members of the same folds, and copies the 53 Dataset911 hold-out pairs byte for byte. The baseline's training
label space is L1-L5. Hold-out reference masks preserve L6 for separate analysis.
For primary paired comparisons involving Dataset912, use L1-L5.

Install and verify the published fold files before training. Follow the
[training guide](../training/README.md) using fresh plans, fingerprints,
preprocessing outputs and checkpoints. Keep hold-out inputs out of fitting and
model selection. To include baseline ensemble inference on the same Dataset911
test images, use RUN_BASELINE=1 with the [inference script](../inference/run_nnunet_inference.sh).
The combined evaluator records the training dataset ID so baseline predictions
can be distinguished from Dataset911 results. The historical evaluator continues
to read historical filenames and emits the canonical ID for joining.

Run the compatibility tests with:

```bash
uv run python -m unittest discover -s tests -v
```
