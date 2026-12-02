import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / folder) for folder in ("analysis", "evaluation")]
import evaluate_bvm_predictions as evaluation
import make_bvm_results_final as runner
import paired_wilcoxon_bvm as statistics


class MetricsTests(unittest.TestCase):
    def test_dice_and_anisotropic_hd95(self):
        a = np.zeros((12, 12, 12), dtype=bool)
        a[1, 1, 1] = True
        b = np.roll(a, 2, axis=2)
        empty = np.zeros_like(a)
        self.assertEqual(evaluation.dice_score(a, a), 1)
        self.assertEqual(evaluation.dice_score(a, b), 0)
        self.assertEqual(evaluation.dice_score(a, empty), 0)
        self.assertEqual(evaluation.dice_score(empty, a), 0)
        self.assertTrue(np.isnan(evaluation.dice_score(empty, empty)))
        self.assertEqual(evaluation.hd95_mm(a, a, (1, 2, 3)), 0)
        self.assertEqual(evaluation.hd95_mm(a, b, (1, 2, 3)), 6)
        self.assertTrue(np.isnan(evaluation.hd95_mm(a, empty, (1, 2, 3))))
        a[2:6, 2:6, 2:6] = True
        b[4:8, 3:8, 2:6] = True
        s, t = evaluation.surface(a), evaluation.surface(b)
        distances = np.r_[distance_transform_edt(~s, sampling=(1, 2, 3))[t],
                          distance_transform_edt(~t, sampling=(1, 2, 3))[s]]
        self.assertAlmostEqual(evaluation.hd95_mm(a, b, (1, 2, 3)), np.percentile(distances, 95))
        large_a = np.zeros((150, 150, 150), dtype=bool)
        large_a[0, 0, 0] = True
        large_b = large_a[::-1, ::-1, ::-1]
        self.assertAlmostEqual(evaluation.hd95_mm(large_a, large_b, (1, 1, 1)), 149*np.sqrt(3))

    def test_geometry_and_labels(self):
        full = np.zeros((4, 5, 6), dtype=np.uint8)
        affine = np.eye(4)
        translated = affine.copy()
        translated[2, 3] = 2
        image = nib.Nifti1Image(full, affine)
        crop = nib.Nifti1Image(full[:, :, 2:], translated)
        np.testing.assert_array_equal(evaluation.common_crop(image, full, crop), full[:, :, 2:])
        mirrored = affine.copy()
        mirrored[0, 0], mirrored[0, 3] = -1, 3
        full[0, 1, 2] = 2
        np.testing.assert_array_equal(
            evaluation.common_crop(nib.Nifti1Image(full[::-1], mirrored), full[::-1], crop), full[:, :, 2:])
        with self.assertRaisesRegex(ValueError, "incompatible"):
            evaluation.compare_geometry(image, nib.Nifti1Image(full, translated), "fixture")
        translated[2, 3] = 2.5
        with self.assertRaisesRegex(ValueError, "integer crop"):
            evaluation.common_crop(image, full, nib.Nifti1Image(full[:, :, 2:], translated))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "label.nii.gz"
            for value, message in ((.5, "fractional"), (np.nan, "nonfinite"), (6, "outside")):
                nib.save(nib.Nifti1Image(np.full((3, 3, 3), value, dtype=np.float32), affine), path)
                with self.assertRaisesRegex(ValueError, message):
                    evaluation.load_mask(path, 5)

    def test_detection_and_connectivity(self):
        g = np.zeros((5, 5, 5), dtype=np.uint8)
        p = g.copy()
        g[0, 0, 0] = 6
        g[4, 4, 4] = 3
        p[0, 0, 0] = p[1, 1, 0] = 1
        p[2, 2, 1] = 1
        p[3, 2, 0] = 2
        states = {1: ("pathological_absence", "collapse_destruction", "annotator"),
                  2: ("anatomically_absent", "anatomic", "annotator"),
                  3: ("annotated", "", "reference"), 6: ("annotated", "", "reference")}
        rows, comps = evaluation.measure(g, p, nib.Nifti1Image(g, np.eye(4)), {"case_id": "fixture"}, states, 5)
        self.assertEqual([r["detection_status"] for r in rows],
                         ["undesired_prediction", "false_positive_level", "complete_fn", "unsupported_label"])
        self.assertEqual([r["component_volume_ml"] for r in comps if r["vertebral_level"] == "L1"], [.002, .001])

    def test_patient_weighting_and_inference(self):
        rows = pd.DataFrame(dict(patient_id=["p"]*4+["q"], case_id=["a", "a", "b", "c", "d"],
                                 vertebral_level=["L1", "L2", "L1", "L1", "L1"],
                                 dice=[0., .2, .7, 1., .4], hd95_mm=[1, 10, 3, 4, 5]))
        exams, patients = statistics.aggregate(rows, ["dice"], [])
        self.assertAlmostEqual(exams.dice.iloc[0], .1)
        self.assertAlmostEqual(patients.dice.iloc[0], .6)
        new = rows.assign(hd95_mm=[.5, np.nan, 2, 3, 4])
        all_levels, common = statistics.paired_levels(rows, new, "hd95_mm")
        self.assertEqual((len(all_levels), len(common)), (5, 4))
        self.assertEqual(statistics.effect([0, 0])["raw_p"], 1.)
        self.assertEqual(statistics.effect([0, 1, 1, -1])["rank_biserial"], 1/3)
        self.assertEqual(statistics.bootstrap([0, 1, 2]), statistics.bootstrap([0, 1, 2]))
        np.testing.assert_allclose(statistics.holm([.01, np.nan, .04, .02]), [.04, np.nan, .08, .06])


class IntegrationTests(unittest.TestCase):
    def test_synthetic_run_with_all_registered_experiments(self):
        records = evaluation.load_assignments()
        lum = [next(r["case_id"] for r in records if r["source"] == "LumVBCanSeg" and r["split"] == split)
               for split in ("train", "test")]
        cases = {"test": [lum[1], "Myel_021", "Myel_052_a", "Myel_052_b", "Myel_052_c"],
                 "train": [lum[0], "Myel_055"]}
        ids = {r["case_id"]: r for r in records}
        states = evaluation.reference_metadata(ids)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            raw, pred, output = (base / name for name in ("raw", "pred", "output"))
            registry = evaluation.experiments()

            def save(path, data, affine):
                path.parent.mkdir(parents=True, exist_ok=True)
                nib.save(nib.Nifti1Image(data, affine), path)

            for split, names in cases.items():
                for case in names:
                    data = np.zeros((8, 8, 10), dtype=np.uint8)
                    for level in range(1, 7):
                        if evaluation.reference_state(case, level, ids[case], states)[0] == "annotated":
                            data[2:4, 2:4, level] = level
                    suffix = "labelsTr" if split == "train" else "labelsTs"
                    for dataset in ("910", "911"):
                        if dataset == "910" and split == "train":
                            continue
                        sub = data if dataset == "910" else data[:, :, :8]
                        save(raw / evaluation.DATASETS[dataset] / suffix / f"{case}.nii.gz", sub, np.eye(4))
                        for exp, (group, trained, arch, source) in registry.items():
                            if (group == "oof") != (split == "train") or source != dataset:
                                continue
                            prediction = sub.copy()
                            if trained == "912":
                                prediction[prediction == 6] = 0
                            if trained == "912" and case == "Myel_052_a":
                                prediction[prediction == 2] = 0
                            save(pred / exp / f"{case}.nii.gz", prediction, np.eye(4))
            with patch.object(evaluation, "expected_cases", side_effect=lambda _, split: set(cases[split])):
                path = pred / next(iter(registry)) / "unexpected.nii.gz"
                path.touch()
                with self.assertRaisesRegex(ValueError, "unexpected.nii.gz|unexpected"):
                    evaluation.evaluate(raw, pred, output)
                path.unlink()
                source = next((pred / next(iter(registry))).glob("*.nii.gz"))
                original = source.read_bytes()
                source.unlink()
                with self.assertRaisesRegex(ValueError, "missing"):
                    evaluation.evaluate(raw, pred, output)
                source.write_bytes(original)
                runner.run(raw, pred, output)
            self.assertTrue((output / "figure4_fov.pdf").is_file())
            data = pd.read_csv(output / "metrics_long.csv")
            self.assertEqual(data.experiment.nunique(), 12)
            self.assertEqual(len(data), (10*5+2*2)*6)
            self.assertEqual(set(data.split), {"test", "validation_oof"})
            results = pd.read_csv(output / "paired_wilcoxon.csv")
            np.testing.assert_allclose(results.groupby("hypothesis_family").size().loc[["A", "B", "C"]], [2, 4, 2])
            b = results.loc[(results.hypothesis_family == "B") & (results.metric == "dice")]
            self.assertTrue((b.mean_difference > 0).all())
            self.assertEqual(b.n_paired_patients.tolist(), [2, 2])
            self.assertEqual(b.n_paired_vertebrae.tolist(), [19, 19])
            hd = results.loc[(results.hypothesis_family == "B") & (results.metric == "hd95_mm")]
            self.assertEqual(hd.n_undefined_vertebrae.tolist(), [1, 1])
            self.assertEqual(hd.n_paired_vertebrae.tolist(), [18, 18])
            for line in (output / "SHA256SUMS").read_text().splitlines():
                expected, name = line.split("  ", 1)
                self.assertEqual(hashlib.sha256((output / name).read_bytes()).hexdigest(), expected)


if __name__ == "__main__":
    unittest.main()
