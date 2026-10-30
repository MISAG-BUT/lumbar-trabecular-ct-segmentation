# Training

Training was done with the standard nnU-Net v2 pipeline on a computing cluster,
without any custom training code, so there are no training scripts in this repository.

- Datasets: `Dataset910_LumbarTrabecularSeg_FullFOV`, `Dataset911_LumbarTrabecularSeg_LumbarCrop`
  (created by the scripts in [`../data_preparation`](../data_preparation)).
- Splits: patient-level 5-fold `splits_final.json`
  ([`create_patient_level_splits_910_911.py`](../data_preparation/create_patient_level_splits_910_911.py)),
  identical for both datasets.
- Configuration: `3d_fullres`, default nnU-Net and ResEncL planners, folds 0-4.

Typical commands:

```bash
nnUNetv2_plan_and_preprocess -d <DATASET_ID> -c 3d_fullres --verify_dataset_integrity
nnUNetv2_train <DATASET_ID> 3d_fullres <FOLD>                    # standard nnU-Net
nnUNetv2_train <DATASET_ID> 3d_fullres <FOLD> -p nnUNetResEncUNetLPlans
```

Use `<DATASET_ID>` `910` or `911` and run each training command for folds `0`–`4`.
The ResEncL plan name matches the inference script.

Inference with the trained models: [`../inference`](../inference).
