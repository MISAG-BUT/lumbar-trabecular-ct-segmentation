# [BVM 2027] Deep Learning Segmentation of the Lumbar Vertebral Trabecular Compartment in CT

## Overview

Repository accompanying the paper **“Deep learning segmentation of the lumbar vertebral trabecular compartment in CT”**, submitted to **Bildverarbeitung für die Medizin 2027 (BVM 2027)**.

**Paper:** publication link to be added after acceptance/publication  
**Models:** Zenodo link to be added after release

**Authors:** Michal Nohel<sup>1,*</sup>, Roman Jakubicek<sup>1</sup>, Vlastimil Valek<sup>2,3</sup>, Marek Dostal<sup>2,4</sup>, Jiri Chmelik<sup>1</sup>

**Affiliations:**

<sup>1</sup> Department of Biomedical Engineering, Faculty of Electrical Engineering and Communication, Brno University of Technology, Brno, Czech Republic<br>
<sup>2</sup> Department of Radiology and Nuclear Medicine, University Hospital Brno, Brno, Czech Republic<br>
<sup>3</sup> Department of Radiology and Nuclear Medicine, Faculty of Medicine, Masaryk University, Brno, Czech Republic<br>
<sup>4</sup> Department of Biophysics, Masaryk University, Brno, Czech Republic

<sup>*</sup> Corresponding author: Michal Nohel (xnohel04@vutbr.cz)

This repository contains the code used for data preparation, nnU-Net training setup, inference, evaluation, quality-control analyses, statistical testing, and generation of paper-ready results.

The framework performs fully automatic 3D segmentation of the **trabecular compartment of lumbar vertebrae** in CT. Two nnU-Net v2 architectures were evaluated:

- standard **3D full-resolution nnU-Net**
- **ResEncL**, the large residual-encoder nnU-Net configuration

Two anatomical input extents were investigated: the original/full field of view and a lumbar-cropped variant.

---

## Datasets

Training and evaluation combine two publicly available CT resources.

| Dataset | Description | Resource |
|---|---|---|
| **Spinal-Multiple-Myeloma-SEG – trabecular extension** | 71 CT examinations from patients with multiple myeloma with expert-validated trabecular compartment annotations. Labels L1–L6 where anatomically present; completely destroyed compartments may be intentionally unlabeled. | [MELBA paper](https://doi.org/10.59275/j.melba.2026-d741) · [Zenodo extension](https://doi.org/10.5281/zenodo.21628233) · [TCIA source dataset](https://doi.org/10.7937/k4qv-hh78) · [Scientific Data paper](https://doi.org/10.1038/s41597-026-08061-x) |
| **LumVBCanSeg** | 185 lumbar CT examinations with voxel-wise cancellous/trabecular compartment annotations of L1–L5. | [Zenodo](https://doi.org/10.5281/zenodo.8181250) |

The revised combined cohort has **256 CT examinations**, with **203 for training**
and **53 for hold-out evaluation**. LumVBCanSeg contributes 148 training and 37
hold-out examinations. Multiple myeloma contributes 55 training and 16 hold-out
examinations.

In the original experiment, the examination released as Myel_081 was assigned to
training while Myel_052_a and Myel_052_b were assigned to the hold-out cohort.
The revision identifies Myel_081 as Myel_052_c and places all three examinations
from patient Myel_052 in the hold-out cohort. This cohort has been evaluated
previously. The revision preserves all other train/test and fold memberships.

### nnU-Net dataset IDs

- `Dataset910_LumbarTrabecularSeg_FullFOV` — full field-of-view variant
- `Dataset911_LumbarTrabecularSeg_LumbarCrop` — lumbar-cropped variant

- Dataset912_LumbarTrabecularSeg_LumVBCanSegOnly - baseline with LumVBCanSeg-only training

The repository includes the [corrected train/test and five-fold definitions](scripts/data_preparation/definitions).
The combined variants share the same folds. Dataset912 retains the LumVBCanSeg
memberships and uses the same 53 test examinations and input geometry as Dataset911.
Dataset911 follows the original methodology and retains the entire most superior
slice containing T10.

---

## Output labels

The models produce a multiclass segmentation of the lumbar vertebral trabecular compartment:

| Label | Structure |
|---:|---|
| 0 | Background |
| 1 | L1 |
| 2 | L2 |
| 3 | L3 |
| 4 | L4 |
| 5 | L5 |
| 6 | L6 |

L6 was rare in the study cohort and should be considered an anatomical edge case rather than a routinely validated target.

---

## Key features

- Fully automatic 3D segmentation of lumbar vertebral trabecular compartments
- Combined training on standard lumbar CT and pathologically altered multiple-myeloma CT
- Standard nnU-Net and ResEncL architectures
- Full-FOV and lumbar-cropped input variants
- Patient-grouped five-fold cross-validation and independent hold-out evaluation
- Five-fold ensemble inference and `fold_all` models
- Dice and HD95 evaluation with explicit handling of pathologically absent compartments
- Analysis of gross cranial false-positive predictions
- Paired case-level Wilcoxon signed-rank testing with Holm correction
- Paired comparison with newly trained LumVBCanSeg-only baseline models (Dataset912)
- Reproducible pipeline from data preparation to paper-ready figures and tables

---

## Repository structure

```text
scripts/
├── data_preparation/   # DICOM -> NIfTI, nnU-Net dataset creation, patient-level splits
├── training/           # nnU-Net training notes and cluster commands
├── inference/          # inference scripts for main and cross-FOV experiments
├── evaluation/         # prediction metrics and reference adjudication
├── analysis/           # QC, Wilcoxon tests, result tables and figures
└── utils/              # helper scripts for inspection and file handling
```

---

## Installation

The project uses [uv](https://docs.astral.sh/uv/) for environment management.

```bash
git clone https://github.com/MISAG-BUT/lumbar-trabecular-ct-segmentation.git
cd lumbar-trabecular-ct-segmentation
uv sync
```

nnU-Net v2 requires the standard environment variables:

```bash
export nnUNet_raw=/path/to/nnUNet_raw
export nnUNet_preprocessed=/path/to/nnUNet_preprocessed
export nnUNet_results=/path/to/nnUNet_results
```

See the [official nnU-Net documentation](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/set_environment_variables.md).

> Some scripts currently contain machine-specific paths used during the study. Adjust them to your local environment or pass the corresponding paths through the script arguments where available.

---

## Workflow

### 1. Data preparation

Follow the [data preparation guide](scripts/data_preparation/README.md) for
source layouts, configurable paths, the identifier correction, and the commands
for Dataset910, Dataset911, and Dataset912.

### 2. Training

Training was performed with nnU-Net v2 on a computing cluster.

See [`scripts/training/`](scripts/training/) for the training commands and notes used in the study.

### 3. Inference

For PBS submission, pilot jobs, data validation, and output transfer, see the
[MetaCentrum inference guide](scripts/inference/README.md).

Five-fold ensemble inference:

```bash
nnUNetv2_predict \
  -i INPUT_FOLDER \
  -o OUTPUT_FOLDER \
  -d 911 \
  -c 3d_fullres \
  -f 0 1 2 3 4
```

Inference with the model trained on the complete 203-examination combined training subset:

```bash
nnUNetv2_predict \
  -i INPUT_FOLDER \
  -o OUTPUT_FOLDER \
  -d 911 \
  -c 3d_fullres \
  -f all
```

For ResEncL, add `-p nnUNetResEncUNetLPlans` to either command. Use dataset ID
`910` for a model trained on full-FOV data. The nnU-Net environment variables
must point to the matching model results and dataset files.

#### Inference by model folder

Alternatively, nnU-Net can load a model directly from its folder. This is useful
when `nnUNet_results` is not set:

```bash
nnUNetv2_predict_from_modelfolder \
  -i INPUT_FOLDER \
  -o OUTPUT_FOLDER \
  -m /path/to/nnUNet_results/Dataset911_LumbarTrabecularSeg_LumbarCrop/nnUNetTrainer__nnUNetPlans__3d_fullres \
  -f 0 1 2 3 4
```

Use the corresponding model folder for the dataset and architecture. For a model
trained on all training cases, replace the fold list with `-f all`. Unlike
`nnUNetv2_predict`, this command takes the model folder with `-m` rather than a
dataset ID and configuration.

To reproduce the paper experiments, follow the [final inference guide](scripts/inference/README.md)
and use the [experiment registry](scripts/inference/experiments.tsv). For local
inference on your own CT data, use the standard nnU-Net commands above.

### 4. Evaluation and analysis

Run the revised evaluation from the repository root:

    uv run python scripts/analysis/make_bvm_results_final.py --raw-root /path/to/nnUNet_raw --pred-root /path/to/predikt_bvm_final --out-dir /path/to/evaluation

See the [evaluation guide](scripts/evaluation/README.md) for inputs and
outputs and the [analysis plan](scripts/evaluation/ANALYSIS_PLAN.md) for
the fixed methodology.

---

## Trained models

Pre-trained models will be released on **Zenodo**. The record will contain:

- `Dataset910` — full-FOV models
  - standard 3D full-resolution nnU-Net
  - ResEncL
- `Dataset911` — lumbar-cropped models
  - standard 3D full-resolution nnU-Net
  - ResEncL
- `fold_0` to `fold_4` for each configuration
- `fold_all` trained on the complete 203-examination combined training subset
- `splits_final.json`
- nnU-Net model metadata (`dataset.json`, `plans.json`, and corresponding configuration files)

**Zenodo:** link to be added after publication of the model record.

---

## Original experiment results

The values below come from the original 204/52 experiment before the patient
identity correction. Revised performance estimates require retraining and new
inference.

The primary experiment used the lumbar-cropped input (`Dataset911`).

| Cohort | Model | Dice | HD95 [mm] |
|---|---|---:|---:|
| LumVBCanSeg test | nnU-Net | 0.964 ± 0.053 | 2.37 ± 5.82 |
| LumVBCanSeg test | ResEncL | **0.967 ± 0.047** | **2.13 ± 5.27** |
| Multiple-myeloma test | nnU-Net | 0.897 ± 0.235 | 5.28 ± 10.01 |
| Multiple-myeloma test | ResEncL | **0.902 ± 0.237** | **3.60 ± 8.55** |

On the original multiple-myeloma hold-out, the paired case-level difference in Dice was not statistically significant (`p_Holm = 0.847`), whereas ResEncL significantly reduced HD95 (`p_Holm = 0.031`).

In the field-of-view experiment, ResEncL trained on full-FOV data (`Dataset910`) achieved a mean Dice of **0.913** with both cropped and full-FOV test inputs, with HD95 values of **3.17 mm** and **3.18 mm**, respectively.

---

## Inference options

In the original experiment, the full-FOV ResEncL model showed the most stable performance across input extents.

Use:

- `fold_0`–`fold_4` ensemble when reproducing the independent-test evaluation setup from the paper
- `fold_all` when a single model trained on the complete 203-examination combined training subset is preferred

The models remain research tools and have not been validated for clinical decision-making. Severe vertebral destruction and rare anatomical variants such as L6 remain challenging.

---

## Citation

The associated manuscript has been submitted to **Bildverarbeitung für die Medizin 2027 (BVM 2027)**.

```bibtex
@inproceedings{nohel2027trabecular,
  title     = {Deep Learning Segmentation of the Lumbar Vertebral Trabecular Compartment in CT},
  author    = {Nohel, Michal and Jakubicek, Roman and Valek, Vlastimil and Dostal, Marek and Chmelik, Jiri},
  booktitle = {Bildverarbeitung für die Medizin 2027},
  year      = {2027}
}
```

The final publication DOI and Zenodo model DOI will be added after publication/release.

If you use the models or code, please also cite the relevant source datasets and nnU-Net.

---

## Related resources

- [Spinal-Multiple-Myeloma-SEG — TCIA](https://doi.org/10.7937/k4qv-hh78)
- [Spinal-Multiple-Myeloma-SEG — Scientific Data](https://doi.org/10.1038/s41597-026-08061-x)
- [Trabecular segmentation extension — MELBA](https://doi.org/10.59275/j.melba.2026-d741)
- [Trabecular segmentation extension — Zenodo](https://doi.org/10.5281/zenodo.21628233)
- [Spinal-Multiple-Myeloma-SEG GitHub repository](https://github.com/MISAG-BUT/Spinal-Multiple-Myeloma-SEG)
- [LumVBCanSeg](https://doi.org/10.5281/zenodo.8181250)
- [nnU-Net](https://github.com/MIC-DKFZ/nnUNet)

---

## License

Released under the [Apache License 2.0](LICENSE).

---

## Acknowledgements

This work was supported by the Ministry of Education, Youth and Sports of the Czech Republic through the **e-INFRA CZ (ID:90254)** and by the **Ministry of Health, Czech Republic — conceptual development of research organization (FNBr, 65269705)**.

We acknowledge the authors and maintainers of the LumVBCanSeg and Spinal-Multiple-Myeloma-SEG datasets, The Cancer Imaging Archive (TCIA), and the developers of [nnU-Net](https://github.com/MIC-DKFZ/nnUNet).