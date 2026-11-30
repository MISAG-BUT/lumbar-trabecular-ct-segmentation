"""Validate BVM raw data, masks, and transported files without modifying inputs."""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data_preparation"))
from create_patient_level_splits_910_911 import DATASETS
from split_definitions import baseline_assignments, load_assignments, load_folds, read_json, validate_assignments

from bvm_audit import raw_files, read_manifest, sha256, snapshot

REGISTRY = Path(__file__).with_name("experiments.tsv")
FOLDS = (0, 1, 2, 3, 4)
CHECKPOINT = "checkpoint_final.pth"
PLANS = {"nnunet": "nnUNetPlans", "resencL": "nnUNetResEncUNetLPlans"}
TRAINER = "nnUNetTrainer"
CONFIGURATION = "3d_fullres"
PREDICTION_METADATA = {"dataset.json", "plans.json", "predict_from_raw_data_args.json"}


def experiments():
    with REGISTRY.open(encoding="ascii", newline="") as stream:
        return {name: (group, trained, architecture, source)
                for group, name, trained, architecture, source in csv.reader(stream, delimiter="\t")}


def expected_cases(dataset, split):
    records = load_assignments()
    if dataset == "912":
        records = baseline_assignments(records)
    return {row["case_id"] for row in records if row["split"] == split}


def require_exact(observed, expected, context):
    if observed != expected:
        raise ValueError(f"{context}: missing={sorted(expected - observed)}, "
                         f"unexpected={sorted(observed - expected)}")


def inventory(folder, cases, suffix, allowed=()):
    entries = list(folder.iterdir())
    if any(not entry.is_file() for entry in entries):
        raise ValueError(f"Unexpected directory or dangling file in {folder}")
    require_exact({entry.name for entry in entries} - set(allowed),
                  {case + suffix for case in cases}, str(folder))


def check_segmentation(image_path, mask_path, allowed_labels):
    image, mask = nib.load(image_path), nib.load(mask_path)
    if (len(image.shape) != 3 or image.shape != mask.shape
            or not np.isfinite(image.affine).all()
            or not np.allclose(image.affine, mask.affine, atol=1e-3, rtol=1e-5)
            or np.linalg.matrix_rank(image.affine[:3, :3]) < 3):
        raise ValueError(f"{mask_path}: invalid shape or affine relative to {image_path}")
    # Small slabs avoid sorting entire volumes or allocating a full voxel-sized label lookup.
    data = np.asarray(mask.dataobj)
    labels = set()
    for start in range(0, mask.shape[2], 32):
        labels.update(np.unique(data[:, :, start:start + 32]).tolist())
    if not labels <= allowed_labels:
        raise ValueError(f"{mask_path}: unexpected or noninteger labels {labels - allowed_labels}")
    return labels - {0}


def label_map(dataset):
    return {"background": 0, **{f"L{i}": i for i in range(1, 6 if dataset == "912" else 7)}}


def validate_dataset(raw, preprocess, dataset):
    directory = raw / DATASETS[dataset]
    rows = read_json(directory / "train_test_split.json")
    keys = ("case_id", "patient_id", "source", "split")
    actual = validate_assignments([{key: row[key] for key in keys} for row in rows])
    expected = load_assignments()
    if dataset == "912":
        expected = baseline_assignments(expected)
    reference = validate_assignments(expected)
    require_exact(actual.keys(), reference.keys(), directory.name)
    for case, row in actual.items():
        if row != reference[case]:
            raise ValueError(f"{directory.name}: assignment mismatch for {case}: {row}")
    train, test = (expected_cases(dataset, s) for s in ("train", "test"))
    counts = Counter((row["source"], row["split"]) for row in actual.values())
    expected_counts = {("LumVBCanSeg", "train"): 148, ("LumVBCanSeg", "test"): 37,
                       ("Myeloma", "test"): 16}
    if dataset != "912":
        expected_counts[("Myeloma", "train")] = 55
    if counts != expected_counts:
        raise ValueError(f"{directory.name}: unexpected cohort totals: {counts}")
    folds = load_folds(rows, baseline=dataset == "912")
    for split_path in (directory / "splits_final.json", preprocess / directory.name / "splits_final.json"):
        if read_json(split_path) != folds:
            raise ValueError(f"CV memberships differ from the versioned folds: {split_path}")
    config = read_json(directory / "dataset.json")
    expected_config = {"labels": label_map(dataset), "numTraining": len(train),
                       "channel_names": {"0": "CT"}, "file_ending": ".nii.gz"}
    for key, value in expected_config.items():
        if config.get(key) != value:
            raise ValueError(f"{directory.name}: wrong dataset.json field {key}")
    for subset, cases in (("Tr", train), ("Ts", test)):
        inventory(directory / f"images{subset}", cases, "_0000.nii.gz")
        inventory(directory / f"labels{subset}", cases, ".nii.gz")
    return {row["case_id"]: row for row in rows}, test


def validate_raw(raw, preprocess):
    for root in (raw, preprocess):
        require_exact({path.name for path in root.iterdir()
                       if re.match(r"^Dataset91[012](?:_|$)", path.name)},
                      set(DATASETS.values()), f"Dataset IDs at {root}")
    cohorts = {dataset: validate_dataset(raw, preprocess, dataset) for dataset in DATASETS}
    cases = cohorts["911"][1]
    for dataset, (_, test) in cohorts.items():
        require_exact(test, cases, f"Dataset{dataset} test cases")
    expected_patient = {"Myel_052_a", "Myel_052_b", "Myel_052_c"}
    require_exact({case for case, row in cohorts["911"][0].items()
                   if row["patient_id"] == "Myel_052" and row["split"] == "test"},
                  expected_patient, "Myel_052 test cases")
    for case in sorted(cases):
        for subdir, suffix in (("imagesTs", "_0000.nii.gz"), ("labelsTs", ".nii.gz")):
            a, b = (raw / DATASETS[dataset] / subdir / (case + suffix) for dataset in ("911", "912"))
            if sha256(a) != sha256(b):
                raise ValueError(f"Dataset911/912 byte mismatch: {subdir}/{a.name}")
        for dataset, (rows, _) in cohorts.items():
            directory = raw / DATASETS[dataset]
            allowable = set(range(6 if rows[case]["source"] == "LumVBCanSeg" else 7))
            labels = check_segmentation(directory / "imagesTs" / (case + "_0000.nii.gz"),
                                        directory / "labelsTs" / (case + ".nii.gz"), allowable)
            # Dataset912 test GT intentionally retains reference L6 outside its training label space.
            if labels != set(rows[case]["labels_present"]):
                raise ValueError(f"Dataset{dataset}: {case} reference labels disagree with split metadata")
    return {"test_cases": len(cases), "train_cases": {
        dataset: len(rows) - len(cases) for dataset, (rows, _) in cohorts.items()}}


def write_manifest(files, destination):
    with destination.open("x", encoding="utf-8", newline="\n") as stream:
        for name, path in sorted(files.items()):
            stream.write(f"{sha256(path)}  {name}\n")


def check_raw_manifest(raw, manifest):
    expected = read_manifest(manifest)
    files = raw_files(raw)
    require_exact(files.keys(), expected.keys(), str(manifest))
    for name, path in files.items():
        if sha256(path) != expected[name]:
            raise ValueError(f"SHA-256 mismatch: {path}")


def model_folder(models, dataset, architecture):
    return models / DATASETS[dataset] / f"{TRAINER}__{PLANS[architecture]}__{CONFIGURATION}"


def validate_published(output, commit=None):
    validated = Counter()
    for name, (group, trained, _, source) in experiments().items():
        cases = expected_cases(source, "train" if group == "oof" else "test")
        directory = output / name
        mask_names = {case + ".nii.gz" for case in cases}
        inventory(directory, cases, ".nii.gz",
                  PREDICTION_METADATA | {"inference_report.json", "SHA256SUMS"})
        report = read_json(directory / "inference_report.json")
        if (report.get("status") != "validated" or report.get("experiment") != name
                or report.get("input_count") != len(cases) or report.get("output_count") != len(cases)
                or report.get("checkpoint") != CHECKPOINT or report.get("dataset") != int(trained)
                or (commit and report.get("git_commit") != commit)):
            raise ValueError(f"Unexpected report: {directory}")
        listed = {}
        for line in (directory / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            digest, filename = line.split("  ", 1)
            if filename in listed:
                raise ValueError(f"Duplicate manifest entry: {directory}/{filename}")
            listed[filename] = digest
        require_exact(listed.keys(), {p.name for p in directory.iterdir()} - {"SHA256SUMS"}, name)
        for filename, digest in listed.items():
            if sha256(directory / filename) != digest:
                raise ValueError(f"SHA-256 mismatch: {directory}/{filename}")
        validated[group] += len(mask_names)
    return {"jobs": len(experiments()), "segmentations": sum(validated.values()),
            "by_group": dict(validated)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("raw", "manifest"):
        command = sub.add_parser(action)
        command.add_argument("--raw", type=Path, required=True)
        if action == "raw":
            command.add_argument("--preprocess", type=Path, required=True)
            command.add_argument("--manifest", type=Path)
            command.add_argument("--receipt", type=Path)
            command.add_argument("--commit")
        else:
            command.add_argument("--output", type=Path, required=True)
    published = sub.add_parser("published")
    published.add_argument("--output", type=Path, required=True)
    published.add_argument("--commit")
    args = parser.parse_args()
    try:
        if args.action == "manifest":
            if args.raw.resolve() in args.output.resolve().parents:
                raise ValueError("Write the manifest outside nnUNet_raw")
            files = raw_files(args.raw)
            if any(not (args.raw / name / "dataset.json").is_file() for name in DATASETS.values()):
                raise ValueError("All three raw datasets must exist")
            write_manifest(files, args.output)
        elif args.action == "published":
            print(json.dumps(validate_published(args.output, args.commit), sort_keys=True))
        else:
            if args.receipt and not args.commit:
                raise ValueError("A receipt requires --commit")
            before = snapshot(args.raw, args.preprocess, args.commit) if args.receipt else None
            report = validate_raw(args.raw, args.preprocess)
            if args.manifest:
                check_raw_manifest(args.raw, args.manifest)
            if args.receipt:
                before["input_sha256"] = {
                    name: sha256(args.raw / name)
                    for name in before["files"]
                    if (name.startswith(DATASETS["910"] + "/imagesTs/")
                        or name.startswith(DATASETS["911"] + "/imagesTs/")
                        or name.startswith(DATASETS["911"] + "/imagesTr/"))
                }
                after = snapshot(args.raw, args.preprocess, args.commit)
                if any(before[key] != value for key, value in after.items()):
                    raise ValueError("Inputs changed during the CPU audit")
                with args.receipt.open("x", encoding="utf-8") as stream:
                    json.dump(before, stream, sort_keys=True)
                    stream.write("\n")
            print(json.dumps(report, sort_keys=True))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Validation failed: {exc}\n")


if __name__ == "__main__":
    main()
