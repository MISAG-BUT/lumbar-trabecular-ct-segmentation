#!/usr/bin/env python3
"""
Script to extract conventional CT DICOM files from TCIA dataset and convert to NIfTI.
Uses pydicom for metadata reading, SimpleITK for DICOM series reading and NIfTI writing.
Filters DICOM files by tag 0008.103E containing "konv" pattern.
Handles multiple follow-up scans (e.g., Myel_12_a, Myel_12_b).
"""

import argparse
import csv
from pathlib import Path
from typing import List
import logging
import SimpleITK as sitk
import pydicom

from dicom_inventory import conventional_series
from identifiers import CT_SUFFIX, patient_id, require_separate_paths


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DICOMProcessor:
    def dicom_to_nifti_sitk(self, dicom_files: List[Path], output_path: Path, series_desc: str) -> bool:
        """Convert DICOM series to NIfTI using SimpleITK."""
        try:
            if not dicom_files or len(dicom_files) == 0:
                logger.warning(f"No DICOM files provided for {series_desc}")
                return False
            
            # Sort DICOM files by Instance Number
            sorted_files = []
            for dcm_file in dicom_files:
                try:
                    dcm = pydicom.dcmread(str(dcm_file), stop_before_pixels=True)
                    instance_num = int(dcm.InstanceNumber) if hasattr(dcm, 'InstanceNumber') else 0
                    sorted_files.append((instance_num, str(dcm_file)))
                except Exception as e:
                    logger.warning(f"Could not read {dcm_file}: {e}")
            
            if not sorted_files:
                logger.warning(f"No valid DICOM files for {series_desc}")
                return False
            
            # Sort by instance number
            sorted_files.sort(key=lambda x: x[0])
            file_paths = [str(f[1]) for f in sorted_files]
            
            logger.info(f"  Reading {len(file_paths)} DICOM files with SITK...")
            
            # Use SITK to read DICOM series
            reader = sitk.ImageSeriesReader()
            reader.SetFileNames(file_paths)
            
            try:
                image = reader.Execute()
                
                if image is None or image.GetNumberOfPixels() == 0:
                    logger.warning(f"Failed to read DICOM series {series_desc}")
                    return False
                
                # Log image info
                size = image.GetSize()
                spacing = image.GetSpacing()
                
                logger.info(f"  Size: {size} (Z={size[2]}, Y={size[1]}, X={size[0]})")
                logger.info(f"  Spacing: {spacing}")
                
                # Negate Z-axis in direction matrix
                direction = list(image.GetDirection())
                direction[8] *= -1  # [2,2] element for Z-axis
                image.SetDirection(direction)
                
                # Cast to float32
                image = sitk.Cast(image, sitk.sitkFloat32)
                
                # Write NIfTI
                writer = sitk.ImageFileWriter()
                writer.SetFileName(str(output_path))
                writer.Execute(image)
                
                logger.info(f"  Saved: {output_path.name}")
                return True
                
            except Exception as e:
                logger.error(f"Error reading DICOM series: {e}")
                return False
                
        except Exception as e:
            logger.error(f"Error in dicom_to_nifti_sitk: {e}")
            return False
    
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--metadata", type=Path, help="TCIA image-data TSV keyed by conventional SeriesInstanceUID")
    args = parser.parse_args()
    require_separate_paths(args.source, args.output)
    if args.output.exists():
        raise FileExistsError(args.output)
    indexed, series = conventional_series(args.source, args.metadata)
    args.output.mkdir(parents=True)
    processor = DICOMProcessor()
    provenance = []
    for case, uid in indexed.items():
        source_id = series[uid][0][0]
        files = [path for _, path in series[uid]]
        output = args.output / f"{source_id}{CT_SUFFIX}"
        if not processor.dicom_to_nifti_sitk(files, output, source_id):
            raise RuntimeError(f"Conversion failed: {case} ({source_id})")
        provenance.append((source_id, case, patient_id(case), uid,
                           files[0].relative_to(args.source), output.name))
    with (args.output / "ct_provenance.tsv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(("source_case_id", "case_id", "patient_id", "series_uid",
                         "first_dicom_path", "nifti_file"))
        writer.writerows(provenance)


if __name__ == "__main__":
    main()
