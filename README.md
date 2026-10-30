# [BVM 2027] TODO: Paper title – Automatic Segmentation of Lumbar Vertebral Trabecular Bone in CT

## Overview

Repository for the paper **"TODO: full paper title"** (BVM 2027).

### Read the paper: TODO (link after publication)

**Authors:** TODO  
**Author affiliations:** TODO  
\* Corresponding author: TODO (e-mail)

This repository contains the code accompanying the paper. The framework performs
fully automatic 3D segmentation of the **trabecular bone of lumbar vertebrae** in CT scans.
The models are based on the [nnU-Net v2 framework](https://github.com/MIC-DKFZ/nnUNet)
and were trained in two variants: standard nnU-Net and the Residual Encoder
(ResEnc L) preset.

## Dataset

Training and evaluation data combine two sources:

| Dataset | Description | Link |
|---|---|---|
| LumVBCanSeg | TODO: number of cases, short description | TODO |
| Spinal-Multiple-Myeloma-SEG (TCIA) | Multiple myeloma patients, conventional CT, expert-corrected trabecular masks | TODO |

Two nnU-Net datasets were built from them (patient-level ~80 % / 20 % train/test split,
follow-ups of the same patient always in the same fold):

- `Dataset910_LumbarTrabecularSeg_FullFOV` – full field of view
- `Dataset911_LumbarTrabecularSeg_LumbarCrop` – cropped to the lumbar region

Number of training / test cases: TODO. Patient-level 5-fold splits are identical for both datasets.

## Key Features

- Trabecular bone segmentation of lumbar vertebrae (L1–L6)
- Two input variants: full FOV and lumbar crop, incl. cross-FOV experiments (2×2)
- Standard nnU-Net and ResEnc L models, 5-fold cross-validation ensemble (and fold `all`)
- Evaluation with Dice, HD95 and volumes, explicit handling of empty masks
- QC of cranial false positives, paired Wilcoxon tests, comparison with a historical baseline
- Reproducible pipeline: data preparation → training → inference → evaluation → analysis

## Repository structure

```
scripts/
├── data_preparation/   # DICOM -> NIfTI, nnU-Net dataset creation, patient-level splits
├── training/           # notes on nnU-Net training (done on a cluster)
├── inference/          # nnU-Net prediction (run_nnunet_inference.sh)
├── evaluation/         # metrics of predictions and of the historical baseline
├── analysis/           # QC, statistics (Wilcoxon), paper-ready results tables/figures
└── utils/              # helpers (e.g. MITK copies for visual inspection)
```

## Usage

### Installation

The project uses [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/MISAG-BUT/lumbar-trabecular-ct-segmentation.git
cd lumbar-trabecular-ct-segmentation
uv sync
```

nnU-Net needs environment variables for raw data, preprocessed data and results, see the
[official instructions](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/set_environment_variables.md):

```bash
export nnUNet_raw=/path/to/nnUNet_raw
export nnUNet_preprocessed=/path/to/nnUNet_preprocessed
export nnUNet_results=/path/to/nnUNet_results
```

> Paths inside the scripts (e.g. `F:/BVM_2027_DATA/...`, `/home/nohel/DATA/...`) are
> machine-specific and must be adjusted. TODO: move them to command-line arguments / config.

### 1. Data preparation

```bash
uv run python scripts/data_preparation/extract_conventional_ct.py          # DICOM -> NIfTI
uv run python scripts/data_preparation/copy_segmentations.py               # align orientation
uv run python scripts/data_preparation/create_dataset910_for_nnUNet.py
uv run python scripts/data_preparation/create_dataset911_from_dataset910.py
uv run python scripts/data_preparation/create_patient_level_splits_910_911.py
```

### 2. Training

Standard nnU-Net v2 training on a cluster, see [scripts/training](scripts/training/README.md).

### 3. Inference

```bash
nnUNetv2_predict_from_modelfolder -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER        # 5-fold ensemble
nnUNetv2_predict_from_modelfolder -i INPUT_FOLDER -o OUTPUT_FOLDER -m MODEL_FOLDER -f all # model trained on all data
```

All experiments of the paper (main, cross-FOV, fold all, out-of-fold):

```bash
DRY_RUN=1 ./scripts/inference/run_nnunet_inference.sh   # only print commands
./scripts/inference/run_nnunet_inference.sh
```

### 4. Evaluation and analysis

```bash
uv run python scripts/evaluation/evaluate_bvm_predictions.py
uv run python scripts/evaluation/evaluate_historical_baseline.py
uv run python scripts/analysis/check_cranial_false_positives.py
uv run python scripts/analysis/paired_wilcoxon_bvm.py
uv run python scripts/analysis/make_bvm_results_final.py
```

Use `--help` on each script for its arguments.

## Model Availability

TODO: pre-trained models (Zenodo / other link) and a list of what is included
(nnU-Net and ResEnc L, Dataset910 / Dataset911, folds 0–4 and `all`).

## Results

TODO: summary table (Dice / HD95) and a figure with example segmentations.

## Recommended Model

TODO: which model/configuration to recommend based on the paper's results.

## Citation

TODO: BibTeX after publication.

```bibtex
@inproceedings{TODO,
  title     = {TODO},
  author    = {TODO},
  booktitle = {Bildverarbeitung für die Medizin 2027},
  year      = {2027}
}
```

## License

Released under the [Apache License 2.0](LICENSE).

## Acknowledgements

TODO: funding, data providers (TCIA, LumVBCanSeg), nnU-Net
([Isensee et al., 2021](https://www.nature.com/articles/s41592-020-01008-z)).


TEST