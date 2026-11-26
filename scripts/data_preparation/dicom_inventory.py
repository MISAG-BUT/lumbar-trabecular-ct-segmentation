"""Discover conventional CT series using DICOM headers and optional TCIA metadata."""

import csv
from collections import defaultdict
from pathlib import Path

import pydicom
from pydicom.errors import InvalidDicomError

from identifiers import ALIASES, MM_ID, canonical_case, index_paths, patient_id


def conventional_series(root, metadata=None):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    by_uid = {}
    if metadata:
        with Path(metadata).open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        source_ids = index_paths(
            (row["Patient ID"].strip() for row in rows if MM_ID.fullmatch(row["Patient ID"].strip())),
            lambda source: source,
        )
        for row in rows:
            source = row["Patient ID"].strip()
            if canonical_case(source) not in source_ids:
                continue
            uid = row["Conventional CT Series Instance UID"].strip()
            if uid:
                if uid in by_uid:
                    raise ValueError(f"Duplicate conventional SeriesInstanceUID in {metadata}: {uid}")
                by_uid[uid] = row["Patient ID"].strip()

    files = defaultdict(list)
    identities = defaultdict(set)
    instances = defaultdict(set)
    alias_folders = set()
    explicit_aliases = {alias.casefold() for alias in (*ALIASES, *ALIASES.values())}
    for path in root.rglob("*"):
        if path.is_dir():
            if path.name.casefold() in explicit_aliases:
                alias_folders.add(path.name.casefold())
            continue
        if not path.is_file():
            continue
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True, specific_tags=[
                "Modality", "PatientID", "SeriesDescription", "SeriesInstanceUID", "SOPInstanceUID",
            ])
        except InvalidDicomError:
            continue
        desc = str(ds.get("SeriesDescription", ""))
        uid = str(ds.get("SeriesInstanceUID", ""))
        if ds.get("Modality") != "CT" or (uid not in by_uid and "_konv" not in desc.lower()):
            continue
        if not uid:
            raise ValueError(f"Missing SeriesInstanceUID: {path}")
        description_id = desc[:desc.lower().find("_konv")] if "_konv" in desc.lower() else ""
        candidates = [description_id, *reversed(path.relative_to(root).parts[:-1]),
                      root.name, str(ds.get("PatientID", ""))]
        source_ids = [candidate for candidate in candidates if MM_ID.fullmatch(candidate)]
        if not source_ids and uid not in by_uid:
            raise ValueError(f"Cannot identify conventional examination: {path}. Provide TCIA metadata.")
        # A patient-level folder or DICOM PatientID may omit a follow-up suffix.
        source_id = next((candidate for candidate in source_ids if candidate.count("_") > 1),
                         source_ids[0] if source_ids else by_uid.get(uid))
        if description_id in source_ids and canonical_case(description_id) == canonical_case(source_id):
            source_id = description_id
        if uid in by_uid and source_id.casefold() == patient_id(by_uid[uid]).casefold():
            source_id = by_uid[uid]
        case = canonical_case(source_id)
        if any(canonical_case(candidate) != case and candidate.casefold() != patient_id(case).casefold()
               for candidate in source_ids):
            raise ValueError(f"Conflicting examination identifiers {source_ids}: {path}")
        if uid in by_uid and canonical_case(by_uid[uid]) != case:
            raise ValueError(f"DICOM and TCIA metadata disagree for {path}")
        instance = str(ds.get("SOPInstanceUID", ""))
        if instance and instance in instances[uid]:
            raise ValueError(f"Duplicate DICOM SOPInstanceUID {instance}: {path}")
        instances[uid].add(instance)
        identities[uid].add(source_id.casefold())
        files[uid].append((source_id, path))
    for original, corrected in ALIASES.items():
        if {original.casefold(), corrected.casefold()} <= alias_folders:
            raise ValueError(f"Conflicting source folders for {corrected}: {original} and {corrected}")
    if not files:
        raise ValueError(f"No conventional CT series found in {root}")
    for uid, ids in identities.items():
        if len(ids) != 1:
            raise ValueError(f"Conflicting source IDs in DICOM series {uid}: {sorted(ids)}")
    for series in files.values():
        series.sort(key=lambda item: item[1])
    return index_paths(files, lambda uid: files[uid][0][0]), files
