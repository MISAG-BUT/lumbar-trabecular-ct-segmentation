#!/usr/bin/env python3
"""Inspect conventional DICOM series without writing imaging files."""

import argparse
from pathlib import Path

from dicom_inventory import conventional_series
from identifiers import patient_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--metadata", type=Path)
    args = parser.parse_args()
    indexed, series = conventional_series(args.source, args.metadata)
    for case, uid in indexed.items():
        print(f"{series[uid][0][0]} -> {case} ({patient_id(case)}), {len(series[uid])} DICOM files")
    print(f"Conventional CT series: {len(indexed)}")


if __name__ == "__main__":
    main()
