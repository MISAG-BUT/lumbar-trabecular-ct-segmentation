# [BVM 2027] Deep Learning Segmentation of the Lumbar Vertebral Trabecular Compartment in CT

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23801586.svg)](https://doi.org/10.5281/zenodo.23801586)

## Overview

This repository accompanies *Deep Learning Segmentation of the Lumbar Vertebral
Trabecular Compartment in CT* at **Bildverarbeitung für die Medizin 2027 (BVM 2027)**.

- **Paper DOI** pending publication
- **Zenodo model DOI** [10.5281/zenodo.23801586](https://doi.org/10.5281/zenodo.23801586) (version 1.0.0)

**Authors** Michal Nohel<sup>1,2,*</sup>, Roman Jakubicek<sup>1</sup>,
Vlastimil Valek<sup>3,4</sup>, Marek Dostal<sup>3,5</sup>, Jiri Chmelik<sup>1</sup>

1. Department of Biomedical Engineering, Faculty of Electrical Engineering and Communication, Brno University of Technology, Brno, Czech Republic
2. Department of Deputy Director for Science and Research, University Hospital & Faculty of Medicine, Ostrava, Czech Republic
3. Department of Radiology and Nuclear Medicine, University Hospital Brno, Brno, 625 00, Czech Republic
4. Department of Radiology and Nuclear Medicine, Faculty of Medicine, Masaryk University, Brno, 625 00, Czech Republic
5. Department of Biophysics, Masaryk University, Brno, 625 00, Czech Republic

**Corresponding author** Michal Nohel (xnohel04@vutbr.cz)

The study compares standard full-resolution 3D nnU-Net and the large
residual-encoder configuration (ResEncL) for segmentation of lumbar vertebral
trabecular compartments in conventional CT. It examines the effects of
training cohort and input field of view (FOV).

## Datasets and patient-level splits

| Source | Examinations | Training | Hold-out |
| --- | ---: | ---: | ---: |
| LumVBCanSeg | 185 | 148 | 37 |
| Spinal-Multiple-Myeloma-SEG trabecular extension | 71 | 55 | 16 |
| **Combined** | **256** | **203** | **53** |

All examinations from the same patient were assigned to the same partition to prevent patient-level data leakage. The hold-out cohort had been evaluated previously and therefore does not constitute a newly collected external validation cohort.

| nnU-Net dataset | Training cohort | Input extent |
| --- | --- | --- |
| `Dataset910_LumbarTrabecularSeg_FullFOV` | Lum+MM (203 examinations) | Original acquisition FOV |
| `Dataset911_LumbarTrabecularSeg_LumbarCrop` | Lum+MM (203 examinations) | Lumbar-cropped variant |
| `Dataset912_LumbarTrabecularSeg_LumVBCanSegOnly` | Lum-only (148 examinations) | LumVBCanSeg training inputs and the same 53 cropped-variant hold-out inputs as Dataset911 |

The lumbar-cropped variant preserves the original extent of LumVBCanSeg
images. Multiple myeloma (MM) scans retain all slices from the inferior end
through the most superior slice containing T10, with the full in-plane
extent preserved. Datasets 910 and 911 share the
[patient-grouped five-fold definitions](scripts/data_preparation/definitions).
Dataset912 retains the LumVBCanSeg training cases in each corresponding fold.

### Output labels and scope

Label 0 is background and labels 1–5 represent the trabecular compartments
of L1–L5. Dataset910 and Dataset911 also define label 6 for L6.
**Dataset912 segments L1–L5 only.** Neither Dataset911 architecture detected
any of the three annotated L6 compartments in the primary experiment.
One was assessed in the hold-out and two in out-of-fold validation.

Whole vertebrae, cortical bone and myeloma lesions are outside the model scope.
Severe vertebral destruction, implants and rare anatomy can compromise
segmentation. The crop-trained models depend on the anatomical input extent.
The models are research tools and have not been validated for clinical
decision-making.

## Final patient-level evaluation

The primary analysis used annotated L1–L5. Metrics were averaged across
levels within each examination, then across examinations within each patient.
Each patient contributed equally. The hold-out contained 37 LumVBCanSeg
examinations and 16 MM examinations from 14 patients. The table reports
**mean ± sample SD** for the lumbar-cropped ensembles.

| Training dataset | Architecture | LumVBCanSeg Dice | LumVBCanSeg HD95 (mm) | MM Dice | MM HD95 (mm) |
| --- | --- | ---: | ---: | ---: | ---: |
| Dataset911 (Lum+MM) | Standard nnU-Net | 0.967 ± 0.027 | 2.27 ± 4.26 | 0.901 ± 0.147 | 5.26 ± 8.39 |
| Dataset911 (Lum+MM) | ResEncL | 0.967 ± 0.027 | 2.07 ± 4.09 | 0.912 ± 0.131 | 4.24 ± 6.39 |
| Dataset912 (Lum-only) | Standard nnU-Net | 0.956 ± 0.056 | 3.25 ± 6.10 | 0.853 ± 0.225 | 16.05 ± 18.20 |
| Dataset912 (Lum-only) | ResEncL | 0.968 ± 0.027 | 2.12 ± 4.21 | 0.804 ± 0.200 | 110.21 ± 35.96 |

The primary [hold-out summaries](results/tables/table1_main.csv) and
[baseline descriptives](results/data/descriptive_statistics.csv) provide the
unrounded values. Internal out-of-fold (OOF) results are descriptive.

Patient-level paired Wilcoxon signed-rank tests used Holm correction within
prespecified families. On the MM hold-out, Dataset911 had lower HD95 than
Dataset912 with both standard nnU-Net (Holm-adjusted p = 0.04101) and ResEncL
(p = 0.0004883). The Dice contrast reached p < 0.05 for ResEncL
(p = 0.0007324). The standard nnU-Net Dice contrast had p = 0.07849.
For Dataset911, the architecture contrasts did not reach significance on
either hold-out cohort. See the [baseline contrasts](results/tables/table2_baseline.csv)
and [complete paired results](results/data/paired_wilcoxon.csv).

### Field-of-view experiment

The exploratory FOV comparison evaluated both input extents on the MM
hold-out. Values are patient-level mean ± SD in the native evaluation domain.

| Training dataset | Architecture | Full CT Dice | Full CT HD95 (mm) | Cropped CT Dice | Cropped CT HD95 (mm) |
| --- | --- | ---: | ---: | ---: | ---: |
| Dataset910 (Full FOV) | Standard nnU-Net | 0.881 ± 0.189 | 6.14 ± 9.38 | 0.906 ± 0.144 | 5.99 ± 8.59 |
| Dataset910 (Full FOV) | ResEncL | 0.902 ± 0.139 | 4.73 ± 7.67 | 0.902 ± 0.138 | 4.89 ± 7.85 |
| Dataset911 (Lumbar crop) | Standard nnU-Net | 0.876 ± 0.189 | 6.32 ± 9.74 | 0.901 ± 0.147 | 5.26 ± 8.39 |
| Dataset911 (Lumbar crop) | ResEncL | 0.884 ± 0.132 | 18.95 ± 25.69 | 0.912 ± 0.131 | 4.24 ± 6.39 |

See the [native FOV results](results/tables/table5_fov.csv) and the
[common-crop sensitivity analysis](results/tables/table5_common_crop.csv).

## Published evaluation results

[results/README.md](results/README.md) describes the final tables, patient-level
metrics, paired contrasts and leave-one-patient-out sensitivity analysis.
To reproduce the manuscript MM boxplot from the included CSV files, run from
the repository root:

```bash
uv run python scripts/analysis/make_bvm_results_final.py --figures-from results/data --out-dir results/figures
```

This command uses two CSV files and performs no inference or new evaluation.
The generated PNG and PDF stay local. See the [figure instructions](results/figures/README.md).

## Repository structure

```text
scripts/
  data_preparation/   source CT and mask preparation, dataset definitions and splits
  training/           nnU-Net training instructions
  inference/          final experiment registry, runner, validation and publication
  evaluation/         prediction evaluation, reference adjudication and analysis plan
  analysis/           statistics, quality control, final tables and figures
  utils/              MITK visualisation utilities
tests/                synthetic regression tests
results/
  tables/             final manuscript tables
  data/               metrics and statistical results
  figures/            local figure reproduction instructions
```

## Installation and inference

Install [uv](https://docs.astral.sh/uv/), then run the following from a terminal:

```bash
git clone https://github.com/MISAG-BUT/lumbar-trabecular-ct-segmentation.git
cd lumbar-trabecular-ct-segmentation
uv sync --locked
```

The lockfile uses **nnU-Net v2.8.1**. Use a compatible PyTorch environment
for your GPU. The [MetaCentrum inference guide](scripts/inference/METACENTRUM.md)
documents the separately validated cluster environment for reproducing the
study runs.

### Trained model archives

The [Zenodo release](https://zenodo.org/records/23801586) (version 1.0.0,
published December 11, 2026) provides one ZIP per dataset:

- `Dataset910_LumbarTrabecularSeg_FullFOV.zip`
- `Dataset911_LumbarTrabecularSeg_LumbarCrop.zip`
- `Dataset912_LumbarTrabecularSeg_LumVBCanSegOnly.zip`

Each archive preserves the original nnU-Net dataset directory and both
`3d_fullres` model configurations. Across the three archives there are
**six model configurations and 36 `checkpoint_final.pth` files**. Each
configuration includes `dataset.json`, `plans.json`, and checkpoints in
`fold_0` through `fold_4` and `fold_all`. The Zenodo split files document the
combined train/hold-out assignment and the cross-validation folds
(`train_test_split.json`, `splits_final.json` and the Dataset912-specific
`splits_final_Dataset912.json`). The record also provides `README.txt` and
`SHA256SUMS.txt`.

Extract the chosen ZIP into your `nnUNet_results` directory. Keep the
dataset, model and fold names intact. Set the standard nnU-Net environment
variables for dataset-ID inference or dataset preparation. For prediction
by model folder, pass the extracted configuration directory directly with
`-m`.

### Predict on your own CT

Use one single-channel 3D NIfTI file per examination, named
`CASEID_0000.nii.gz`. Preserve spacing, origin and orientation. Match the
input FOV to the model. Prepare the anatomical crop before inference for
crop-trained models.

From the repository root, replace the input, output and model paths below
with your paths. These examples use Dataset911.

```bash
uv run --locked nnUNetv2_predict_from_modelfolder -i INPUT -o OUTPUT -m "nnUNet_results/Dataset911_LumbarTrabecularSeg_LumbarCrop/nnUNetTrainer__nnUNetPlans__3d_fullres" -f 0 1 2 3 4 -chk checkpoint_final.pth
uv run --locked nnUNetv2_predict_from_modelfolder -i INPUT -o OUTPUT_RESENCL -m "nnUNet_results/Dataset911_LumbarTrabecularSeg_LumbarCrop/nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres" -f 0 1 2 3 4 -chk checkpoint_final.pth
```

The article's hold-out results use the fold 0–4 ensembles. Each internal OOF
case uses its corresponding fold model. The supplementary `fold_all` variant
uses a single model fitted on the complete training subset (203 examinations
for Datasets 910 and 911, 148 for Dataset912). It was not evaluated in the
article.

```bash
uv run --locked nnUNetv2_predict_from_modelfolder -i INPUT -o OUTPUT_ALL -m "nnUNet_results/Dataset911_LumbarTrabecularSeg_LumbarCrop/nnUNetTrainer__nnUNetPlans__3d_fullres" -f all -chk checkpoint_final.pth
```

### Reproduce the study workflow

1. Prepare Datasets 910–912 with the [data preparation guide](scripts/data_preparation/README.md), including the approved splits.
2. Follow the [training guide](scripts/training/README.md) for standard nnU-Net and ResEncL.
3. Use the [final inference guide](scripts/inference/README.md) and [experiment registry](scripts/inference/experiments.tsv) for hold-out ensembles, FOV, baseline and OOF predictions.
4. Follow the [evaluation guide](scripts/evaluation/README.md) and [analysis plan](scripts/evaluation/ANALYSIS_PLAN.md) to reproduce the tabulated results.

## Citation

### BVM 2027 paper

Cite the associated BVM 2027 paper and the versioned Zenodo model record.
The paper DOI is pending publication.

```bibtex
@inproceedings{nohel2027trabecular,
  title     = {Deep Learning Segmentation of the Lumbar Vertebral Trabecular Compartment in CT},
  author    = {Nohel, Michal and Jakubicek, Roman and Valek, Vlastimil and Dostal, Marek and Chmelik, Jiri},
  booktitle = {Bildverarbeitung für die Medizin 2027},
  year      = {2027}
}
```

### Trained nnU-Net models

```bibtex
@misc{nohel_2026_23801586,
  author    = {Nohel, Michal and Jakubicek, Roman and Valek, Vlastimil and Dostál, Marek and Chmelik, Jiri},
  title     = {{[BVM 2027]} Deep Learning Segmentation of the Lumbar Vertebral Trabecular Compartment in {CT} -- Trained {nnU-Net} Models},
  month     = dec,
  year      = {2026},
  publisher = {Brno University of Technology},
  version   = {1.0.0},
  doi       = {10.5281/zenodo.23801586},
  url       = {https://doi.org/10.5281/zenodo.23801586}
}
```

### Spinal-Multiple-Myeloma-SEG publications and datasets

If you use these data, please cite both the original TCIA dataset and its
Scientific Data publication. When using the trabecular annotations, please
also cite both the Zenodo extension dataset and its MELBA publication.

**Scientific Data publication**

```bibtex
@article{nohel2026spinalmm,
  author  = {Nohel, Michal and Valek, Vlastimil and Rohan, Tomas and Stork, Martin and Jakubicek, Roman and Chmelik, Jiri and Dostal, Marek},
  title   = {{Spinal-Multiple-Myeloma-SEG}: Segmentation of spinal multiple myeloma lesions in dual-energy {CT}},
  journal = {Scientific Data},
  year    = {2026},
  volume  = {13},
  number  = {1},
  pages   = {1709},
  doi     = {10.1038/s41597-026-08061-x},
  url     = {https://doi.org/10.1038/s41597-026-08061-x}
}
```

**Original TCIA dataset (Version 1)**

```bibtex
@dataset{nohel2026spinalmm_tcia,
  author    = {Nohel, Michal and Valek, Vlastimil and Rohan, Tomas and Stork, Martin and Jakubicek, Roman and Chmelik, Jiri and Dostál, Marek},
  title     = {Segmentation of spinal multiple myeloma lesions in dual-energy {CT} ({Spinal-Multiple-Myeloma-SEG})},
  year      = {2026},
  version   = {1},
  publisher = {The Cancer Imaging Archive},
  doi       = {10.7937/k4qv-hh78},
  url       = {https://doi.org/10.7937/k4qv-hh78}
}
```

**MELBA publication**

```bibtex
@article{nohel2026trabecular_melba,
  author  = {Nohel, Michal and Valek, Vlastimil and Krejci, Katerina and Jakubicek, Roman and Dostal, Marek and Chmelik, Jiri},
  title   = {{Spinal-Multiple-Myeloma-SEG}: A Dual-Energy {CT} Dataset Extended with Trabecular Bone Segmentation of Lumbar Vertebrae},
  journal = {Machine Learning for Biomedical Imaging},
  year    = {2026},
  volume  = {2026},
  issue   = {Special Issue on MICCAI Open Data 2026},
  pages   = {854--861},
  doi     = {10.59275/j.melba.2026-d741},
  url     = {https://doi.org/10.59275/j.melba.2026-d741}
}
```

**Trabecular Bone Segmentation Extension (Version 2 of Spinal-Multiple-Myeloma-SEG)**

```bibtex
@dataset{nohel2026trabecular_zenodo,
  author    = {Nohel, Michal and Valek, Vlastimil and Krejčí, Kateřina and Jakubicek, Roman and Dostál, Marek and Chmelik, Jiri},
  title     = {{Spinal-Multiple-Myeloma-SEG}: Trabecular Bone Segmentation Extension},
  year      = {2026},
  version   = {1.0.0},
  publisher = {Brno University of Technology},
  doi       = {10.5281/zenodo.21628232},
  url       = {https://doi.org/10.5281/zenodo.21628232}
}
```

### Additional references

Please also cite the relevant source data and methods:

- [LumVBCanSeg: A Lumbar Vertebral Body Cancellous Bone Segmentation Dataset](https://doi.org/10.5281/zenodo.8181250)
- [nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation](https://doi.org/10.1038/s41592-020-01008-z)
- [nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation](https://doi.org/10.1007/978-3-031-72114-4_47)

## License

The source code is licensed under the [Apache License 2.0](LICENSE).
Consult the Zenodo model record for the terms applicable to the weights.
The source dataset records linked above list CC BY 4.0 and provide their
attribution and usage terms.

## Acknowledgements

This work was supported by the Ministry of Education, Youth and Sports of the Czech Republic through the **e-INFRA CZ (ID:90254)** and by the **Ministry of Health, Czech Republic - conceptual development of research organization (FNBr, 65269705)**.

We acknowledge the authors and maintainers of LumVBCanSeg and
Spinal-Multiple-Myeloma-SEG, The Cancer Imaging Archive (TCIA), and the
developers of [nnU-Net](https://github.com/MIC-DKFZ/nnUNet).
