# BVM 2027 – lumbar trabecular segmentation

Working repository for the BVM 2027 study: nnU-Net v2 segmentation of lumbar
trabecular bone (Dataset910 FullFOV, Dataset911 LumbarCrop).

## Structure

```
scripts/
├── data_preparation/   # DICOM -> NIfTI, nnU-Net dataset creation, patient-level splits
├── training/           # notes on nnU-Net training (done on a cluster)
├── inference/          # nnU-Net prediction (run_nnunet_inference.sh)
├── evaluation/         # metrics of predictions and of the historical baseline
├── analysis/           # QC, statistics (Wilcoxon), paper-ready results tables/figures
└── utils/              # helpers (e.g. MITK copies for visual inspection)
```

## Typical workflow

1. `data_preparation/extract_conventional_ct.py` – extract conventional CT, convert to NIfTI
2. `data_preparation/copy_segmentations.py` – copy segmentations and align orientation
3. `data_preparation/create_dataset910_for_nnUNet.py`, `create_dataset911_from_dataset910.py`
4. `data_preparation/create_patient_level_splits_910_911.py`
5. Training with `nnUNetv2_train` (see `scripts/training/`)
6. `inference/run_nnunet_inference.sh`
7. `evaluation/evaluate_bvm_predictions.py`, `evaluation/evaluate_historical_baseline.py`
8. `analysis/*` – false-positive QC, Wilcoxon test, `make_bvm_results_final.py`

## Setup

```bash
uv sync
uv run python scripts/<folder>/<script>.py --help
```

Paths inside the scripts are machine-specific and need to be adjusted.
