#!/usr/bin/env python3
"""Install the published folds for the corrected nnU-Net datasets."""

import argparse
import json
from pathlib import Path

from identifiers import require_separate_paths
from split_definitions import (baseline_assignments, load_assignments, load_folds,
                               read_json, validate_assignments)

DATASETS = {
    "910": "Dataset910_LumbarTrabecularSeg_FullFOV",
    "911": "Dataset911_LumbarTrabecularSeg_LumbarCrop",
    "912": "Dataset912_LumbarTrabecularSeg_LumVBCanSegOnly",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", required=True, type=Path)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--preprocessed-root", type=Path)
    destination.add_argument("--transport-only", action="store_true",
                             help="Write splits_final.json in each raw dataset")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=["910", "911"])
    args = parser.parse_args()
    if args.preprocessed_root is not None:
        require_separate_paths(args.raw_root, args.preprocessed_root)
    outputs = {}
    for dataset in args.datasets:
        name = DATASETS[dataset]
        raw = args.raw_root / name
        records = read_json(raw / "train_test_split.json")
        reference = load_assignments()
        if dataset == "912":
            reference = baseline_assignments(reference)
        keys = ("case_id", "source", "patient_id", "split")
        actual = [{key: row[key] for key in keys} for row in records]
        if validate_assignments(actual) != validate_assignments(reference):
            raise ValueError(f"{name} differs from the published revision assignments")
        train = {row["case_id"] for row in records if row["split"] == "train"}
        for subfolder, suffix in (("imagesTr", "_0000.nii.gz"), ("labelsTr", ".nii.gz")):
            ids = {path.name.removesuffix(suffix) for path in (raw / subfolder).glob(f"*{suffix}")}
            if ids != train:
                raise ValueError(f"Unexpected training inventory in {raw / subfolder}")
        if args.transport_only:
            target = raw / "splits_final.json"
        else:
            for folder in args.preprocessed_root.glob(f"Dataset{dataset}_*"):
                if folder.name != name:
                    raise FileExistsError(f"Dataset ID {dataset} is occupied: {folder}")
            target = args.preprocessed_root / name / "splits_final.json"
        if target.exists():
            raise FileExistsError(target)
        outputs[target] = load_folds(records, baseline=dataset == "912")
    for target, folds in outputs.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8") as stream:
            json.dump(folds, stream, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    main()
