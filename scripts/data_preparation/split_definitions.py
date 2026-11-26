"""Load and validate the published BVM revision assignments."""

import json
from collections import Counter

from identifiers import DEFINITIONS, canonical_case, patient_id


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_assignments():
    return read_json(DEFINITIONS / "train_test_split.json")


def validate_assignments(records):
    by_case = {}
    patient_splits = {}
    for row in records:
        case = row["case_id"]
        patient = (row["source"], row["patient_id"])
        split = row["split"]
        if case in by_case or case != canonical_case(case) or patient[1] != patient_id(case):
            raise ValueError(f"Duplicate or invalid identity: {row}")
        if split not in {"train", "test"} or patient_splits.setdefault(patient, split) != split:
            raise ValueError(f"Invalid split or patient leakage: {row}")
        by_case[case] = row
    return by_case


def validate_folds(records, folds):
    by_case = validate_assignments(records)
    expected = {case for case, row in by_case.items() if row["split"] == "train"}
    seen = Counter()
    if len(folds) != 5:
        raise ValueError("Expected five validation folds")
    for fold in folds:
        train, val = set(fold["train"]), set(fold["val"])
        if (len(train) != len(fold["train"]) or len(val) != len(fold["val"])
                or not train or not val or train & val or train | val != expected):
            raise ValueError("Fold must partition the training cases exactly")
        def patients(cases):
            return {(by_case[case]["source"], by_case[case]["patient_id"]) for case in cases}
        if patients(train) & patients(val):
            raise ValueError("Patient leakage within fold")
        seen.update(val)
    if seen != Counter(expected):
        raise ValueError("Every training case must appear exactly once in validation")


def apply_assignments(cases):
    reference = validate_assignments(load_assignments())
    actual = validate_assignments([
        dict(case, split=reference.get(case["case_id"], {}).get("split", "train"))
        for case in cases
    ])
    if actual.keys() != reference.keys():
        raise ValueError(f"Cohort mismatch: missing {sorted(reference.keys() - actual.keys())}; "
                         f"unexpected {sorted(actual.keys() - reference.keys())}")
    for case in cases:
        row = reference[case["case_id"]]
        if (case["patient_id"], case["source"]) != (row["patient_id"], row["source"]):
            raise ValueError(f"Identity differs from the reference: {case['case_id']}")
        case["split"] = row["split"]


def baseline_assignments(records):
    return [row for row in records if row["source"] == "LumVBCanSeg" or row["split"] == "test"]


def load_folds(records, baseline=False):
    folds = read_json(DEFINITIONS / "splits_final.json")
    if baseline:
        keep = {row["case_id"] for row in records if row["split"] == "train"}
        folds = [{key: [case for case in ids if case in keep] for key, ids in fold.items()}
                 for fold in folds]
    validate_folds(records, folds)
    return folds
