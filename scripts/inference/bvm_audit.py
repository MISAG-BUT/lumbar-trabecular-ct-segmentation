"""Track the identity and filesystem state of a completed raw-data audit."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

DATASET_NAMES = (
    "Dataset910_LumbarTrabecularSeg_FullFOV",
    "Dataset911_LumbarTrabecularSeg_LumbarCrop",
    "Dataset912_LumbarTrabecularSeg_LumVBCanSegOnly",
)


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def read_manifest(path):
    hashes = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        parts = name.split("/")
        if (not re.fullmatch("[a-f0-9]{64}", digest) or name in hashes
                or parts[0] not in DATASET_NAMES or any(p in {"", ".", ".."} for p in parts)
                or "\\" in name):
            raise ValueError(f"Invalid or duplicate manifest entry: {name}")
        hashes[name] = digest
    if not hashes:
        raise ValueError("Empty raw manifest")
    return hashes


def raw_files(raw):
    return {path.relative_to(raw).as_posix(): path
            for name in DATASET_NAMES for path in (raw / name).rglob("*") if path.is_file()}


def snapshot(raw, preprocess, commit):
    for root in (raw, preprocess):
        names = {entry.name for entry in root.iterdir()
                 if re.match(r"^Dataset91[012](?:_|$)", entry.name)}
        if names != set(DATASET_NAMES):
            raise ValueError(f"Dataset IDs changed under {root}: {sorted(names)}")
    files = raw_files(raw)
    metadata = {}
    for name in DATASET_NAMES:
        folder = preprocess / name
        for path in [folder / "splits_final.json", *folder.glob("*.json")]:
            metadata[path.relative_to(preprocess).as_posix()] = sha256(path)
    return dict(schema=1, commit=commit, raw=str(raw.absolute()), preprocess=str(preprocess.absolute()),
                preprocess_metadata=metadata,
                files={key: file_state(path) for key, path in files.items()})


def file_state(path):
    info = path.stat()
    return [info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino]


def check_receipt(raw, preprocess, receipt, commit):
    approved = json.loads(receipt.read_text(encoding="utf-8"))
    current = snapshot(raw, preprocess, commit)
    for key, value in current.items():
        if approved.get(key) != value:
            old = approved.get(key, {})
            detail = next((name for name in sorted(set(old) | set(value))
                           if old.get(name) != value.get(name)), "") if isinstance(old, dict) and isinstance(value, dict) else ""
            raise ValueError(f"CPU audit is stale ({key} {detail}); perform the audit again")
    hashes = approved.get("input_sha256")
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("CPU audit has no CT hashes")
    return approved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "preprocess", "receipt"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    try:
        state = check_receipt(args.raw, args.preprocess, args.receipt, args.commit)
        print(f"CPU audit is current: {len(state['files'])} files")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Audit check failed: {exc}\n")


if __name__ == "__main__":
    main()
