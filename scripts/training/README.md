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
nnUNetv2_plan_and_preprocess -d 910 -c 3d_fullres --verify_dataset_integrity
nnUNetv2_train 910 3d_fullres <FOLD>        # FOLD = 0..4
```

Inference with the trained models: [`../inference`](../inference).
