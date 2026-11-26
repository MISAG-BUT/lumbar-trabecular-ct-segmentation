"""Shared examination identifiers and resource indexing for the BVM pipeline."""

import json
import re
from pathlib import Path

DEFINITIONS = Path(__file__).resolve().parent / "definitions"
ALIASES = json.loads((DEFINITIONS / "examination_aliases.json").read_text(encoding="utf-8"))
MM_ID = re.compile(r"myel_(\d+)(?:_[a-z0-9]+)*", re.IGNORECASE)
CT_SUFFIX = "_konv.nii.gz"
TRABECULAR_SUFFIX = "_trabecular_spine_segmentation.nii.gz"
SPINE_SUFFIX = "_spine_segmentation.nii.gz"


def canonical_case(source_id):
    if not MM_ID.fullmatch(source_id):
        return source_id
    normalized = "Myel_" + source_id[5:].lower()
    return ALIASES.get(normalized, normalized)


def patient_id(case_id):
    case_id = canonical_case(case_id)
    match = MM_ID.fullmatch(case_id)
    return f"Myel_{match[1]}" if match else case_id.removeprefix("Lum_")


def index_paths(paths, source_id):
    """Index one resource collection, rejecting duplicate canonical identities."""
    indexed = {}
    for path in sorted(paths):
        original = source_id(path)
        case = canonical_case(original)
        if case in indexed:
            raise ValueError(f"Conflicting entries for {case}: {indexed[case]} and {path}")
        indexed[case] = path
    return indexed


def index_nifti(root, suffix, *, recursive=False):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    paths = root.rglob(f"*{suffix}") if recursive else root.glob(f"*{suffix}")
    return index_paths(
        (path for path in paths if path.is_file()
         and not (suffix == SPINE_SUFFIX and path.name.endswith(TRABECULAR_SUFFIX))
         and MM_ID.fullmatch(path.name.removesuffix(suffix))),
        lambda path: path.name.removesuffix(suffix),
    )


def require_separate_paths(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError(f"Source and output must be separate: {source} and {output}")
