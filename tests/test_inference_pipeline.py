"""Regression tests for the inference registry and publication checks."""

import errno
import json
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import patch
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "inference"))
from bvm_audit import check_receipt, snapshot
from run_bvm_pbs_experiment import predict_command, validate_predictions
from bvm_publication import publish
from split_definitions import load_assignments, load_folds
from validate_bvm_inference import (
    CHECKPOINT, DATASETS, FOLDS, check_raw_manifest, check_segmentation,
    expected_cases, experiments, raw_files, write_manifest,
)


class InferenceTests(unittest.TestCase):
    def test_registry_names_and_original_inference_settings(self):
        table = experiments()
        self.assertEqual(sum(entry[0] != "oof" for entry in table.values()), 10)
        expected_names = {
            f"pred_{dataset}_{architecture}_cv5_{extent}Input"
            for dataset in ("910", "911") for architecture in ("nnunet", "resencL")
            for extent in ("full", "crop")
        } | {
            f"pred_{dataset}_{architecture}_cv5_{ending}"
            for dataset, ending in (("912", "cropInput"), ("911", "oofValidation"))
            for architecture in ("nnunet", "resencL")
        }
        self.assertEqual(set(table), expected_names)
        self.assertEqual(table["pred_912_resencL_cv5_cropInput"], ("baseline", "912", "resencL", "911"))
        self.assertEqual(table["pred_911_nnunet_cv5_fullInput"], ("cross", "911", "nnunet", "910"))
        self.assertEqual(expected_cases("910", "test"), expected_cases("912", "test"))
        command = predict_command("images", "out", "model", FOLDS)
        self.assertEqual(command[command.index("-chk") + 1], CHECKPOINT)
        self.assertEqual(command[command.index("-f") + 1:command.index("-chk")], list("01234"))
        self.assertEqual(command[command.index("-step_size") + 1], "0.5")
        self.assertNotIn("--disable_tta", command)
        self.assertNotIn("--save_probabilities", command)

    def test_prediction_checks_allow_empty_but_reject_wrong_geometry_or_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            images, predictions = root / "images", root / "predictions"
            images.mkdir()
            predictions.mkdir()
            voxels = np.zeros((2, 3, 4), dtype=np.uint8)
            image, prediction = images / "case_0000.nii.gz", predictions / "case.nii.gz"
            nib.save(nib.Nifti1Image(voxels, np.eye(4)), image)
            nib.save(nib.Nifti1Image(voxels, np.eye(4)), prediction)
            self.assertEqual(validate_predictions(predictions, images, {"case"}, "912"), ["case"])
            voxels[0, 0, 0] = 6
            nib.save(nib.Nifti1Image(voxels, np.eye(4)), prediction)
            self.assertEqual(check_segmentation(image, prediction, set(range(7))), {6})
            with self.assertRaisesRegex(ValueError, "unexpected or noninteger labels"):
                validate_predictions(predictions, images, {"case"}, "912")
            affine = np.eye(4)
            affine[0, -1] = 3
            nib.save(nib.Nifti1Image(voxels, affine), prediction)
            with self.assertRaisesRegex(ValueError, "affine"):
                validate_predictions(predictions, images, {"case"}, "911")
            with self.assertRaisesRegex(ValueError, "missing=.*another"):
                validate_predictions(predictions, images, {"case", "another"}, "911")
            (predictions / "extra.nii.gz").touch()
            with self.assertRaisesRegex(ValueError, "unexpected=.*extra"):
                validate_predictions(predictions, images, {"case"}, "911")

    def test_oof_folds_cover_only_their_validation_cases(self):
        table = experiments()
        self.assertEqual(sum(row[0] == "oof" for row in table.values()), 2)
        folds = load_folds(load_assignments())
        self.assertEqual([len(fold["val"]) for fold in folds], [42, 40, 41, 40, 40])
        seen = set()
        for index, fold in enumerate(folds):
            cases = set(fold["val"])
            self.assertFalse(cases & (seen | set(fold["train"])))
            seen.update(cases)
            command = predict_command("in", "out", "model", (index,))
            self.assertEqual(command[command.index("-f")+1:command.index("-chk")], [str(index)])
        self.assertEqual(seen, expected_cases("911", "train"))

    def test_receipt_requires_fresh_raw_manifest_and_preprocessing_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw, preprocess = root / "raw", root / "preprocess"
            for name in DATASETS.values():
                (preprocess / name).mkdir(parents=True)
                (preprocess / name / "splits_final.json").write_text("[]", encoding="ascii")
            for name in DATASETS.values():
                (raw / name).mkdir(parents=True)
            data = raw / DATASETS["910"] / "dataset.json"
            data.write_text("{}", encoding="ascii")
            manifest, receipt = root / "SHA256SUMS", root / "receipt.json"
            write_manifest(raw_files(raw), manifest)
            receipt.write_text(json.dumps(dict(snapshot(raw, preprocess, "commit"), input_sha256={"fixture": "hash"})), encoding="utf-8")
            check_receipt(raw, preprocess, receipt, "commit")
            with self.assertRaisesRegex(ValueError, "stale.*commit"):
                check_receipt(raw, preprocess, receipt, "another")
            split = preprocess / DATASETS["910"] / "splits_final.json"
            split.write_text("[1]", encoding="ascii")
            with self.assertRaisesRegex(ValueError, "stale.*preprocess_metadata"):
                check_receipt(raw, preprocess, receipt, "commit")
            split.write_text("[]", encoding="ascii")
            data.write_text("[]", encoding="ascii")
            with self.assertRaisesRegex(ValueError, "stale.*files"):
                check_receipt(raw, preprocess, receipt, "commit")

    def test_publish_falls_back_only_for_unsupported_rename(self):
        for error in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP, errno.EACCES):
            with self.subTest(error=error), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                pending = root / ".jobs" / "attempt" / "publication"
                pending.mkdir(parents=True)
                final = root / "pred_final"
                with patch("bvm_publication.rename_noreplace", side_effect=OSError(error, "failure")), \
                     patch.object(Path, "symlink_to", autospec=True) as link:
                    if error == errno.EACCES:
                        with self.assertRaises(PermissionError):
                            publish(pending, final)
                        link.assert_not_called()
                    else:
                        self.assertEqual(publish(pending, final), "symlink")
                        self.assertEqual(root / link.call_args.args[1], pending)
                        self.assertTrue(link.call_args.kwargs["target_is_directory"])

    def test_fallback_does_not_replace_empty_directory_and_has_one_concurrent_winner(self):
        # Model atomic entry creation with mkdir, including on Windows
        # machines that do not grant the test user symlink privileges.
        def create_entry(path, destination, **_kwargs):
            path.mkdir()
            (path / "destination").write_text(destination, encoding="utf-8")

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pending = [root / name for name in ("first", "second")]
            for directory in pending:
                directory.mkdir()
            final = root / "pred_final"
            final.mkdir()
            with patch("bvm_publication.rename_noreplace", side_effect=OSError(errno.EINVAL, "unsupported")), \
                 patch.object(Path, "symlink_to", new=create_entry):
                with self.assertRaises(FileExistsError):
                    publish(pending[0], final)
                self.assertEqual(list(final.iterdir()), [])
                final.rmdir()
                start = Barrier(2)
                def attempt(directory):
                    start.wait()
                    try:
                        publish(directory, final)
                    except FileExistsError:
                        return None
                    return directory.name

                with ThreadPoolExecutor(max_workers=2) as pool:
                    winners = [name for name in pool.map(attempt, pending) if name is not None]
                self.assertEqual(len(winners), 1)
                self.assertEqual((final / "destination").read_text(encoding="utf-8"), winners[0])
                self.assertTrue(all(directory.is_dir() for directory in pending))

    def test_transport_manifest_rejects_changed_or_extra_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw = root / "raw"
            dataset = raw / DATASETS["910"]
            dataset.mkdir(parents=True)
            file = dataset / "dataset.json"
            file.write_text("{}", encoding="ascii")
            manifest = root / "SHA256SUMS"
            write_manifest(raw_files(raw), manifest)
            check_raw_manifest(raw, manifest)
            file.write_text("[]", encoding="ascii")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                check_raw_manifest(raw, manifest)
            (dataset / "extra.json").touch()
            with self.assertRaisesRegex(ValueError, "unexpected"):
                check_raw_manifest(raw, manifest)


if __name__ == "__main__":
    unittest.main()
