# Plan, preprocess and train

Create the raw datasets using the [data preparation guide](../data_preparation/README.md).
Use **nnU-Net v2.8.1** and set `nnUNet_raw`, `nnUNet_preprocessed` and
`nnUNet_results` to separate directories. Verify the raw training inventory
before planning. Fit the plans and normalisation statistics on `imagesTr`
for each dataset. The folds of each architecture share the resulting plan.

| Dataset | Training cohort | Input extent |
| --- | --- | --- |
| 910 | 148 LumVBCanSeg + 55 MM examinations | Original FOV |
| 911 | Same 203 examinations as 910 | Lumbar-cropped variant |
| 912 | 148 LumVBCanSeg examinations | Lum-only training with the Dataset911 hold-out geometry |

Keep hold-out cases out of fitting and model selection. Use the same
training protocol across datasets within each architecture.

## Standard nnU-Net and ResEncL

Run these commands in the configured environment. Replace `DATASET_ID`
with `910`, `911` or `912`; run each planner once per dataset.

```bash
nnUNetv2_plan_and_preprocess -d DATASET_ID -c 3d_fullres --verify_dataset_integrity
nnUNetv2_plan_and_preprocess -d DATASET_ID -c 3d_fullres -pl nnUNetPlannerResEncL --verify_dataset_integrity
```

Install or verify the dataset-specific `splits_final.json` in
`nnUNet_preprocessed` before training. Run both commands for each dataset
with `FOLD` set in turn to `0`, `1`, `2`, `3`, `4` and `all`.

```bash
nnUNetv2_train DATASET_ID 3d_fullres FOLD -tr nnUNetTrainer -p nnUNetPlans
nnUNetv2_train DATASET_ID 3d_fullres FOLD -tr nnUNetTrainer -p nnUNetResEncUNetLPlans
```

The model release includes all six folds for both architectures on all
three datasets. The study uses folds 0?4 for hold-out ensembles and OOF
predictions. The supplementary `fold_all` model uses the full training
subset and was not evaluated in the paper. See the
[inference guide](../inference/README.md) for prediction.

Record the software versions, trainer and plan IDs, command lines,
spacing and resampling, hardware, runtime and available seed information.
The [MetaCentrum guide](../inference/METACENTRUM.md) records the original
inference environment.
