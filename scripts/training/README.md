# Training the revised experiment

Prepare the raw datasets and install the versioned folds using the
[data preparation guide](../data_preparation/README.md). Use fresh nnU-Net
raw, preprocessed, and results roots for this revision. Before planning, verify
that each raw dataset agrees with its published training inventory. Record the
nnU-Net version, trainer, plan ID, command line, target spacing and resampling,
hardware, training duration, and available seeds for each run.

The project lock file specifies nnU-Net 2.8.1. Pin the environment used for the
new experiment. Plan both 3D full-resolution variants using the training data:

```bash
nnUNetv2_plan_and_preprocess -d "$DATASET_ID" -c 3d_fullres --verify_dataset_integrity
nnUNetv2_plan_and_preprocess -d "$DATASET_ID" -c 3d_fullres \
  -pl nnUNetPlannerResEncL --verify_dataset_integrity
nnUNetv2_train "$DATASET_ID" 3d_fullres "$FOLD" -tr nnUNetTrainer -p nnUNetPlans
nnUNetv2_train "$DATASET_ID" 3d_fullres "$FOLD" -tr nnUNetTrainer -p nnUNetResEncUNetLPlans
```

Train folds 0 through 4 and all for Dataset910 and Dataset911. Train folds 0
through 4 for Dataset912 for the paired ensemble comparison. Dataset912 has 148
LumVBCanSeg training examinations and uses the same hold-out input geometry as
Dataset911. Match the baseline and combined training protocols within each
architecture. Fit plans and normalization statistics using the respective raw
training inventory. The commands above use one training-cohort plan per dataset
and architecture, shared across the folds.

Follow the [final inference guide](../inference/README.md) and
[experiment registry](../inference/experiments.tsv) for the paper's test
ensembles, cross-FOV, Dataset912 baseline, and out-of-fold experiments.
For optional local `fold_all` prediction, use the standard nnU-Net
[model-folder command](../../README.md#inference-by-model-folder).
