"""Release compatibility and end-to-end preparation with small synthetic volumes."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import nibabel as nib
import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom import __version__ as pydicom_version
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "data_preparation"
sys.path.insert(0, str(SCRIPTS))

import create_dataset911_from_dataset910 as crop
from dicom_inventory import conventional_series
from identifiers import CT_SUFFIX, SPINE_SUFFIX, TRABECULAR_SUFFIX, index_nifti, patient_id
from split_definitions import load_assignments, load_folds, validate_assignments


def run_script(name, *args):
    result = subprocess.run([sys.executable, "-B", str(SCRIPTS / f"{name}.py"), *map(str, args)],
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise AssertionError(result.stderr + result.stdout[-3000:])


def dicom_header(path, source, description, uid):
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.PatientID = source
    ds.Modality = "CT"
    ds.SeriesDescription = description
    ds.SeriesInstanceUID = uid
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = generate_uid()
    ds.InstanceNumber = 1
    ds.ImagePositionPatient = [0, 0, 0]
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.PixelSpacing = [1, 1]
    ds.SliceThickness = 1
    ds.Rows = ds.Columns = 2
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelData = np.zeros((2, 2), dtype="<u2").tobytes()
    options = ({"enforce_file_format": True} if int(pydicom_version.split(".")[0]) >= 3
               else {"write_like_original": False})
    ds.save_as(path, **options)


class PreparationTests(unittest.TestCase):
    def test_dicom_old_and_nested_new_layouts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            uid = generate_uid()
            dicom_header(root / "old/Myel_081/study/1.dcm", "Myel_081", "Myel_081_konv", uid)
            dicom_header(root / "new/Myel_052/study/Myel_052_c/1.dcm", "Myel_052", "CT_konv", uid)
            tsv = root / "metadata.tsv"
            tsv.write_text(
                "Patient ID\tConventional CT Series Instance UID\n"
                f"Myel_081\t{uid}\n", encoding="utf-8",
            )
            for release, source in (("old", "Myel_081"), ("new", "Myel_052_c")):
                cases, inventory = conventional_series(root / release, tsv)
                self.assertEqual(list(cases), ["Myel_052_c"])
                self.assertEqual(inventory[uid][0][0], source)
                out = root / f"nifti-{release}"
                run_script("extract_conventional_ct", "--source", root / release,
                           "--metadata", tsv, "--output", out)
                self.assertEqual(nib.load(out / f"{source}{CT_SUFFIX}").shape, (2, 2, 1))
                self.assertIn(f"{source}\tMyel_052_c\tMyel_052", (out / "ct_provenance.tsv").read_text())
            dicom_header(root / "old/Myel_052_c/study/1.dcm", "Myel_052_c",
                         "Myel_052_c_konv", generate_uid())
            with self.assertRaisesRegex(ValueError, "Conflicting.*Myel_052_c"):
                conventional_series(root / "old")

    def test_duplicate_nifti_aliases_and_patient_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for source in ("Myel_081", "Myel_052_c"):
                (root / f"{source}{CT_SUFFIX}").touch()
            with self.assertRaisesRegex(ValueError, "Conflicting entries for Myel_052_c"):
                index_nifti(root, CT_SUFFIX)
        records = load_assignments()
        for row in records:
            if row["case_id"] == "Myel_052_c":
                row["split"] = "train"
        with self.assertRaisesRegex(ValueError, "patient leakage"):
            validate_assignments(records)

    def test_align_masks_from_different_releases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for folder in ("ct", "trab", "spine"):
                (root / folder).mkdir()
            image = nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.int16), np.eye(4))
            nib.save(image, root / "ct" / f"Myel_081{CT_SUFFIX}")
            trab = root / "trab" / f"Myel_052_c{TRABECULAR_SUFFIX}"
            spine = root / "spine" / f"Myel_081{SPINE_SUFFIX}"
            for file in (trab, spine):
                nib.save(image, file)
            original = [file.read_bytes() for file in (trab, spine)]
            out = root / "aligned"
            run_script("copy_segmentations", "--ct-root", root / "ct",
                       "--trabecular-root", root / "trab", "--spine-root", root / "spine", "--output", out)
            self.assertTrue((out / trab.name).exists())
            self.assertTrue((out / spine.name).exists())
            self.assertEqual(list(index_nifti(out, SPINE_SUFFIX)), ["Myel_052_c"])
            self.assertEqual([file.read_bytes() for file in (trab, spine)], original)

    def test_margin_rounding_clamping_and_zero_override(self):
        spine = np.zeros((3, 4, 16), dtype=np.uint8)
        spine[0, 0, 3] = 17
        self.assertEqual(crop.determine_z_stop_from_t10(spine, 3.0)["z_stop"], 11)
        self.assertEqual(crop.determine_z_stop_from_t10(spine, 3.0, 0)["z_stop"], 4)
        bounded = crop.determine_z_stop_from_t10(spine[:, :, :8], 3.0)
        self.assertEqual(bounded["requested_margin_voxels"], 7)
        self.assertEqual(bounded["retained_margin_voxels"], 4)
        self.assertEqual(bounded["retained_margin_mm"], 12)
        self.assertTrue(bounded["margin_clipped"])
        with self.assertRaises(ValueError):
            crop.determine_z_stop_from_t10(spine, 3.0, -1)

    def test_crop_rejects_partial_loss_of_a_label(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            affine = np.diag([1.0, 2.0, 3.0, 1.0])
            image = np.zeros((3, 4, 16), dtype=np.uint8)
            target = image.copy()
            target[0, 0, [1, 12]] = 1
            spine = image.copy()
            spine[0, 0, 3] = 17
            paths = [root / name for name in ("ct.nii.gz", "target.nii.gz", "spine.nii.gz")]
            for data, path in zip((image, target, spine), paths):
                nib.save(nib.Nifti1Image(data, affine), path)
            record = {"case_id": "Myel_052_c", "original_case_id": "Myel_081",
                      "source": "Myeloma", "patient_id": "Myel_052", "split": "test"}
            with patch.object(crop, "get_dataset910_files", return_value=paths[:2]), \
                 patch.object(crop, "get_myeloma_spine_segmentation", return_value=paths[2]):
                with self.assertRaisesRegex(ValueError, "discard 1 annotated trabecular voxels"):
                    crop.crop_myeloma_case(record, 20.0)

    def test_mixed_release_preparation_and_nn_unet_folds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for folder in ("lum", "ct", "trab", "spine"):
                (root / folder).mkdir()
            shape = (3, 4, 16)
            affine = np.diag([1.0, 2.0, 3.0, 1.0])
            affine[:3, 3] = [3, -4, 9]
            image = nib.Nifti1Image(np.arange(np.prod(shape), dtype=np.int16).reshape(shape), affine)
            target_data = np.zeros(shape, dtype=np.uint8)
            target_data[0, 0, :5] = np.arange(1, 6)
            mask = nib.Nifti1Image(target_data, affine)
            spine_data = np.zeros(shape, dtype=np.uint8)
            spine_data[:, :, 3] = 17
            spine = nib.Nifti1Image(spine_data, affine)
            records = load_assignments()
            for row in records:
                case = row["case_id"]
                if row["source"] == "LumVBCanSeg":
                    stem = case.removeprefix("Lum_")
                    nib.save(image, root / "lum" / f"{stem}.nii.gz")
                    nib.save(mask, root / "lum" / f"{stem}_seg.nii.gz")
                else:
                    ct_case = "Myel_081" if case == "Myel_052_c" else case
                    nib.save(image, root / "ct" / f"{ct_case}{CT_SUFFIX}")
                    nib.save(mask, root / "trab" / f"{case}{TRABECULAR_SUFFIX}")
                    nib.save(spine, root / "spine" / f"{ct_case}{SPINE_SUFFIX}")

            def prepare(release):
                raw, pre = root / f"raw-{release}", root / f"pre-{release}"
                run_script("create_dataset910_for_nnUNet", "--lum-root", root / "lum",
                           "--mm-ct-root", root / "ct", "--trabecular-root", root / "trab",
                           "--raw-root", raw)
                run_script("create_dataset911_from_dataset910", "--raw-root", raw,
                           "--spine-root", root / "spine",
                           *(["--cranial-margin-mm", "20"] if release == "new" else []))
                run_script("create_dataset912_lum_only", "--raw-root", raw)
                run_script("create_patient_level_splits_910_911", "--raw-root", raw,
                           "--preprocessed-root", pre, "--datasets", "910", "911", "912")
                run_script("create_patient_level_splits_910_911", "--raw-root", raw,
                           "--transport-only", "--datasets", "910", "911", "912")
                for dataset in raw.iterdir():
                    self.assertEqual((dataset / "splits_final.json").read_bytes(),
                                     (pre / dataset.name / "splits_final.json").read_bytes())
                return raw, pre

            old_raw, old_pre = prepare("old")
            legacy_ct = root / "ct" / f"Myel_081{CT_SUFFIX}"
            legacy_ct.rename(root / "ct" / f"Myel_052_c{CT_SUFFIX}")
            new_raw, new_pre = prepare("new")
            for old in sorted(old_raw.iterdir()):
                new = new_raw / old.name
                a, b = [json.loads((folder / "train_test_split.json").read_text())
                        for folder in (old, new)]
                def assignments(rows):
                    return [(r["case_id"], r["patient_id"], r["split"]) for r in rows]
                self.assertEqual(assignments(a), assignments(b))
                target = next(r for r in b if r["case_id"] == "Myel_052_c")
                self.assertEqual(target["original_case_id"], "Myel_052_c")
                self.assertEqual(target["source_label"], f"Myel_052_c{TRABECULAR_SUFFIX}")
                self.assertEqual(target["split"], "test")
                for suffix in ("imagesTs/Myel_052_c_0000.nii.gz", "labelsTs/Myel_052_c.nii.gz"):
                    self.assertEqual((old / suffix).read_bytes(), (new / suffix).read_bytes())
                fold_file = Path(old.name) / "splits_final.json"
                self.assertEqual((old_pre / fold_file).read_bytes(), (new_pre / fold_file).read_bytes())
                baseline = old.name.startswith("Dataset912_")
                self.assertEqual(json.loads((new_pre / fold_file).read_text()), load_folds(b, baseline))
                self.assertEqual(len(list((new / "imagesTr").iterdir())), 148 if baseline else 203)
                self.assertEqual(len(list((new / "imagesTs").iterdir())), 53)
                if baseline:
                    self.assertFalse(list((new / "imagesTr").glob("Myel_*")))
            crop_raw = next(new_raw.glob("Dataset911_*"))
            baseline_raw = next(new_raw.glob("Dataset912_*"))
            for folder in ("imagesTs", "labelsTs"):
                for path in (crop_raw / folder).iterdir():
                    self.assertEqual(path.read_bytes(), (baseline_raw / folder / path.name).read_bytes())
            cropped_image = nib.load(crop_raw / "imagesTs" / "Myel_052_c_0000.nii.gz")
            cropped_target = nib.load(crop_raw / "labelsTs" / "Myel_052_c.nii.gz")
            np.testing.assert_array_equal(cropped_image.affine, affine)
            np.testing.assert_array_equal(cropped_target.affine, affine)
            np.testing.assert_array_equal(np.asarray(cropped_image.dataobj), np.asarray(image.dataobj)[:, :, :11])
            np.testing.assert_array_equal(np.asarray(cropped_target.dataobj), target_data[:, :, :11])
            self.assertEqual(np.count_nonzero(cropped_target.dataobj), np.count_nonzero(target_data))
            with (crop_raw / "crop_parameters.csv").open(newline="") as stream:
                row = next(r for r in csv.DictReader(stream) if r["case_id"] == "Myel_052_c")
            self.assertEqual(float(row["requested_margin_mm"]), 20)
            self.assertEqual(float(row["retained_margin_mm"]), 21)
            self.assertEqual(int(row["retained_margin_voxels"]), 7)
            self.assertEqual(row["margin_clipped"], "False")
            self.assertEqual({patient_id(f"Myel_052_{letter}") for letter in "abc"}, {"Myel_052"})


if __name__ == "__main__":
    unittest.main()
