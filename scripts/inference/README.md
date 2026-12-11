# Inference with the published models

## Run a model locally

Install **nnU-Net v2.8.1** in a compatible PyTorch environment using the
[official nnU-Net instructions](https://github.com/MIC-DKFZ/nnUNet). Download
the desired model archive from the Zenodo release listed in the
[project README](../../README.md#trained-model-archives), verify its checksum
and extract it under a directory of your choice.

Save each conventional CT as a single-channel 3D NIfTI named
`CASEID_0000.nii.gz`. Preserve its physical geometry and match the input
field of view (FOV) to the model. The lumbar-cropped models require the
anatomical crop before inference. See the [dataset preparation guide](../data_preparation/README.md#input-geometry).

Pass the extracted configuration directory to `-m`. The commands below use
Dataset911. Replace the input, output and model paths with your own paths.

```bash
nnUNetv2_predict_from_modelfolder -i "input_ct" -o "predictions/standard" -m "models/Dataset911_LumbarTrabecularSeg_LumbarCrop/nnUNetTrainer__nnUNetPlans__3d_fullres" -f 0 1 2 3 4 -chk checkpoint_final.pth
nnUNetv2_predict_from_modelfolder -i "input_ct" -o "predictions/resencl" -m "models/Dataset911_LumbarTrabecularSeg_LumbarCrop/nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres" -f 0 1 2 3 4 -chk checkpoint_final.pth
```

The paper's hold-out experiments use ensembles of folds 0?4. All three
archives also include an optional single model, `fold_all`, for each
architecture. To use it, pass `-f all` and choose a separate output directory.
The paper did not evaluate `fold_all`.

## Reproduce the study predictions

Use [experiments.tsv](experiments.tsv), whose columns are group, output
directory name, model dataset ID, architecture and input dataset ID.

- **Main, cross-FOV and baseline (10 experiments).** Run the indicated model
  with folds 0?4 on `imagesTs` from the indicated input dataset. Dataset912
  models use the Dataset911 inputs.
- **Out-of-fold (OOF, two experiments).** For each Dataset911 architecture,
  take only each fold's validation cases from `imagesTr` using the
  [published folds](../data_preparation/definitions/splits_final.json).
  Predict each subset separately with `-f FOLD`, then collect one mask per
  case in the registry's output directory. OOF results are internal and
  descriptive. The folds share a plan fitted on the training cohort.

Use `checkpoint_final.pth`, sliding-window step `0.5`, Gaussian weighting,
standard mirroring and the standard nnU-Net export. The study used two
preprocessing and two export workers (`-npp 2 -nps 2`), with no additional
postprocessing. Keep the 12 registry output names under a common prediction
root for the [evaluator](../evaluation/README.md). The
[MetaCentrum guide](METACENTRUM.md) preserves the original compute environment,
PBS commands and integrity checks.
