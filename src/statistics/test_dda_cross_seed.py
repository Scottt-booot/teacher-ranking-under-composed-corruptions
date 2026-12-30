"""Small synthetic acceptance cases for the analysis handoff."""

import csv
import json
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dda_cross_seed import joint_counts, report_tables, rpr_table, write_report
from dda_eval_inputs import (CLASSES, DATA_FILES, DATASETS, LOGIT_FIELDS, MODELS,
                             SEEDS, TEACHERS, load_evaluation, sha256_file)


HEADER = ("dataset", "image_id", "condition", "model", "seed", "label", "prediction")


def fixture(root, dataset="cifar10.1_v6", *, with_logits=True, n_images=20, demo=False):
    _, conditions = DATASETS[dataset]
    labels = (np.arange(n_images) % 10).astype(np.uint8)
    label_path = root / "labels.npy"
    np.save(label_path, np.tile(labels, 5 if dataset == "cifar10_c" else 1))
    digest = sha256_file(label_path)
    data = {key: digest if key == "labels" else "1" * 64 for key in DATA_FILES[dataset]}
    manifest = {"schema_version": 1, "dataset": dataset, "n_images": n_images,
                "class_names": CLASSES, "labels": {"path": label_path.name, "sha256": digest}, "runs": []}
    uniforms = np.random.default_rng(4220).random((len(conditions), n_images)) if demo else None
    for number, seed in enumerate(SEEDS):
        path = root / f"{seed}.csv"
        rows = []
        for c, condition in enumerate(conditions):
            for m, model in enumerate(MODELS):
                if demo:
                    accuracy = (0.81 - (c % 9) / 70
                                + (0, 0.042 + np.sin(c / 3) * 0.051,
                                   0.035, 0.018 + np.cos(c / 4) * 0.031,
                                   0.042 + np.sin(c / 4) * 0.035)[m])
                    if m >= 2:
                        accuracy += (number - 1) * (m - 2.7) * 0.009
                for i, label in enumerate(labels):
                    accuracy_cutoff = (4 + m * 2 + c + (number if m >= 2 else 0)) % 16 + 2
                    correct = uniforms[c, i] < accuracy if demo else i % 20 < accuracy_cutoff
                    prediction = int(label) if correct else (int(label) + 1) % 10
                    row = [dataset, i, condition, model, "na" if m < 2 else seed, label, prediction]
                    if with_logits:
                        row.extend(10 if j == prediction else 0 for j in range(10))
                    rows.append(row)
        random.Random(seed).shuffle(rows)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow((*HEADER, *LOGIT_FIELDS) if with_logits else HEADER)
            writer.writerows(rows)
        hashes = {model: f"{m + (number if m >= 2 else 0) + 10:064x}"
                  for m, model in enumerate(MODELS)}
        manifest["runs"].append({
            "seed": seed, "conditions": list(reversed(conditions)),
            "prediction_files": {path.name: sha256_file(path)}, "dataset_sha256": data,
            "image_order_sha256": "2" * 64, "source_sha256": {"dda_corruptions.py": "3" * 64},
            "view_sha256": {condition: "4" * 64 for condition in conditions},
            "view_seed": None if dataset == "cifar10_c" else 42,
            "checkpoint_sha256": hashes,
            "selected_checkpoint_sha256": {model: hashes[model] for model in MODELS if model not in TEACHERS},
        })
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_shuffled_rows_and_report(self):
        evaluation = load_evaluation(fixture(self.root), test=True)
        self.assertEqual(evaluation.predictions[42]["T_A"][0, :8].tolist(), [0, 1, 2, 3, 4, 5, 7, 8])
        tables = report_tables(evaluation, 50)
        self.assertEqual(len(tables["per_seed_accuracy"]), 75)
        self.assertEqual(len(tables["rq2_order_effects"]), 6)
        self.assertEqual(len(tables["rq2_blocks"]), 24)
        self.assertEqual(len(tables["rq3_calibration"]), 75 * 5)
        first = tables["condition_contrasts"][0]
        self.assertAlmostEqual(first["delta_t_pp"], 10)
        self.assertTrue(first["eligible"])
        for row in tables["rq3_events"]:
            if row["n"]:
                self.assertAlmostEqual(row["benefit_pct"] - row["harm_pct"], row["net_pp"])
        destination = self.root / "result"
        write_report(destination, evaluation, tables, synthetic=True, n_resamples=50)
        self.assertTrue(json.loads((destination / "validation.json").read_text())["synthetic"])
        with self.assertRaises(FileExistsError):
            write_report(destination, evaluation, tables, synthetic=True, n_resamples=50)

    def test_prediction_only_report(self):
        evaluation = load_evaluation(fixture(self.root, with_logits=False), test=True)
        tables = report_tables(evaluation, 10)
        self.assertIn("rq3_events", tables)
        self.assertNotIn("rq3_calibration", tables)

    def test_split_csv_and_teacher_only_logits(self):
        path = fixture(self.root)
        manifest = json.loads(path.read_text())
        for run in manifest["runs"]:
            original = self.root / f"{run['seed']}.csv"
            with original.open(newline="", encoding="utf-8") as handle:
                header, *rows = list(csv.reader(handle))
            for name, keep in (("teachers", True), ("students", False)):
                target = self.root / f"{run['seed']}_{name}.csv"
                with target.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(header if keep else header[:len(HEADER)])
                    writer.writerows((row if keep else row[:len(HEADER)])
                                     for row in rows if (row[3] in TEACHERS) == keep)
                run["prediction_files"][target.name] = sha256_file(target)
            del run["prediction_files"][original.name]
        path.write_text(json.dumps(manifest))
        evaluation = load_evaluation(path, test=True)
        tables = report_tables(evaluation, 10)
        self.assertEqual({row["model"] for row in tables["rq3_calibration"]}, set(TEACHERS))
        self.assertTrue(any(row["stratum"] == "teacher_high_conf_error" for row in tables["rq3_events"]))

    def test_corrupt_inputs_fail(self):
        path = fixture(self.root)
        original = json.loads(path.read_text())
        csv_path = self.root / "42.csv"
        with csv_path.open(newline="", encoding="utf-8") as handle:
            header, first, *rest = list(csv.reader(handle))
        bad_label = first.copy()
        bad_label[5] = str((int(first[5]) + 1) % 10)
        for message, data in (
            ("label mismatch", [bad_label, *rest]),
            ("duplicate", [first, first, *rest]),
            ("missing", rest),
        ):
            with self.subTest(message=message):
                with csv_path.open("w", newline="", encoding="utf-8") as handle:
                    csv.writer(handle).writerows([header, *data])
                updated = json.loads(json.dumps(original))
                updated["runs"][0]["prediction_files"][csv_path.name] = sha256_file(csv_path)
                path.write_text(json.dumps(updated))
                with self.assertRaisesRegex(ValueError, message):
                    load_evaluation(path, test=True)

    def test_provenance_mismatch(self):
        path = fixture(self.root)
        manifest = json.loads(path.read_text())
        manifest["runs"][1]["view_sha256"]["clean"] = "5" * 64
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "view_sha256: clean"):
            load_evaluation(path, test=True)
        manifest["runs"][1]["view_sha256"]["clean"] = "4" * 64
        manifest["runs"][1]["selected_checkpoint_sha256"]["S0"] = "5" * 64
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "weight differs from selected"):
            load_evaluation(path, test=True)

    def test_supplemental_shapes_and_labels(self):
        for dataset, n_conditions in (("cifar10_test", 25), ("cifar10_c", 75)):
            with self.subTest(dataset=dataset):
                path = fixture(self.root, dataset, with_logits=False)
                evaluation = load_evaluation(path, test=True)
                self.assertEqual(evaluation.labels.shape, (n_conditions, 20))
                self.assertEqual(len(report_tables(evaluation, 10)["per_seed_accuracy"]), 3 * n_conditions)
        labels = np.load(self.root / "labels.npy")
        labels[[20, 21]] = labels[[21, 20]]
        np.save(self.root / "labels.npy", labels)
        manifest = json.loads(path.read_text())
        manifest["labels"]["sha256"] = sha256_file(self.root / "labels.npy")
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "severity slices"):
            load_evaluation(path, test=True)

    def test_joint_bootstrap_uses_the_same_ids(self):
        rng = np.random.default_rng(19)
        correct = rng.integers(0, 2, size=(3, 5, 2, 20), dtype=np.int8)
        _, _, boot_teacher, boot_students = joint_counts(correct, 7, 83)
        ids = np.random.default_rng(83).integers(20, size=(7, 20))
        for b, draw in enumerate(ids):
            np.testing.assert_array_equal(boot_teacher[b], (correct[0, 1] - correct[0, 0])[:, draw].sum(1))
            for seed in range(3):
                for j, (lhs, rhs) in enumerate(((4, 3), (3, 2), (4, 2))):
                    diff = correct[seed, lhs] - correct[seed, rhs]
                    np.testing.assert_array_equal(boot_students[b, seed, j], diff[:, draw].sum(1))

    def test_exact_threshold_ties_and_empty_rpr(self):
        teacher = np.array([9, 10, -10, 11])
        student = np.array([8, 0, -1, -2])
        bootstrap = np.array([[0, 9, 0, 0], [9, 10, -10, 11]])
        rows = rpr_table({"family": [0, 1, 2, 3], "empty": []}, teacher, student,
                         bootstrap, np.broadcast_to(student, bootstrap.shape), 2000)
        self.assertEqual((rows[0]["eligible"], rows[0]["preserved"], rows[0]["ties"], rows[0]["reversed"]), (3, 1, 1, 1))
        self.assertEqual(rows[0]["bootstrap_empty_fraction"], 0)
        self.assertEqual(rows[1]["bootstrap_empty_fraction"], 0.5)
        self.assertEqual(rows[2]["rpr"], "N/A")
        common = rpr_table({}, teacher, student, bootstrap,
                           np.broadcast_to(student, bootstrap.shape), 2000, [[0, 1, 2, 3]])
        self.assertEqual(common[0]["eligible"], 0)
        self.assertEqual(common[1]["bootstrap_empty_fraction"], 1)
        teacher[0] = 10
        bootstrap[1, 0] = 10
        common = rpr_table({}, teacher, student, bootstrap,
                           np.broadcast_to(student, bootstrap.shape), 2000, [[0, 1, 2, 3]])
        self.assertEqual(common[0]["eligible"], 2)
        self.assertEqual(common[1]["bootstrap_empty_fraction"], 0.5)


if __name__ == "__main__":
    unittest.main()
