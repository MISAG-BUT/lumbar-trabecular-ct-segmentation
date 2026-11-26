#!/usr/bin/env python3
"""Prepare the LumVBCanSeg-only baseline with Dataset911 test inputs."""

import argparse
import json
import shutil
from pathlib import Path

from create_patient_level_splits_910_911 import DATASETS
from split_definitions import baseline_assignments, load_assignments, read_json, validate_assignments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", required=True, type=Path)
    args = parser.parse_args()
    source = args.raw_root / DATASETS["911"]
    output = args.raw_root / DATASETS["912"]
    if any(args.raw_root.glob("Dataset912_*")):
        raise FileExistsError("Dataset ID 912 is occupied in the raw root")
    records = read_json(source / "train_test_split.json")
    keys = ("case_id", "source", "patient_id", "split")
    if (validate_assignments([{k: row[k] for k in keys} for row in records])
            != validate_assignments(load_assignments())):
        raise ValueError("Dataset911 does not match the published revision assignments")
    records = baseline_assignments(records)
    files = []
    for row in records:
        case = row["case_id"]
        split = "Tr" if row["split"] == "train" else "Ts"
        files.extend((Path(f"images{split}") / f"{case}_0000.nii.gz",
                      Path(f"labels{split}") / f"{case}.nii.gz"))
    for path in files:
        if not (source / path).is_file():
            raise FileNotFoundError(source / path)
    config = read_json(source / "dataset.json")
    config.update(
        name=DATASETS["912"].split("_", 1)[1],
        description="LumVBCanSeg-only training and Dataset911 hold-out inputs",
        numTraining=sum(row["split"] == "train" for row in records),
    )
    del config["labels"]["L6"]
    output.mkdir()
    for folder in ("imagesTr", "labelsTr", "imagesTs", "labelsTs"):
        (output / folder).mkdir()
    for path in files:
        shutil.copy2(source / path, output / path)
    for name, data in (("dataset.json", config), ("train_test_split.json", records)):
        (output / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
