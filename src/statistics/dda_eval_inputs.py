"""Read existing prediction CSVs using a verified handoff manifest."""

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


SEEDS = (42, 2026, 4220)
TEACHERS = ("T_A", "T_AR")
STUDENTS = ("S0", "S_A", "S_AR")
MODELS = (*TEACHERS, *STUDENTS)
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog",
           "horse", "ship", "truck")
PAIRS = (("noise", "jpeg"), ("blur", "pixelation"))
LEVELS = (1, 2, 3)
SINGLES = tuple(f"{op}_l{level}" for pair in PAIRS for op in pair for level in LEVELS)
CHAINS = tuple(f"{order}_l{level}" for a, b in PAIRS
               for order in (f"{a}_then_{b}", f"{b}_then_{a}") for level in LEVELS)
PROJECT_CONDITIONS = ("clean", *SINGLES, *CHAINS)
CORRUPTIONS = (
    "brightness", "contrast", "defocus_blur", "elastic_transform", "fog",
    "frost", "gaussian_noise", "glass_blur", "impulse_noise", "jpeg_compression",
    "motion_blur", "pixelate", "shot_noise", "snow", "zoom_blur",
)
CORRUPTION_CONDITIONS = tuple(f"{corruption}_s{level}" for corruption in CORRUPTIONS
                              for level in range(1, 6))
DATASETS = {
    "cifar10.1_v6": (2000, PROJECT_CONDITIONS),
    "cifar10_test": (10000, PROJECT_CONDITIONS),
    "cifar10_c": (10000, CORRUPTION_CONDITIONS),
}
DATA_FILES = {
    "cifar10.1_v6": ("images", "labels"),
    "cifar10_test": ("test_batch",),
    "cifar10_c": ("labels", *(f"{name}.npy" for name in CORRUPTIONS)),
}
ROW_FIELDS = {"dataset", "image_id", "condition", "model", "seed", "label", "prediction"}
LOGIT_FIELDS = tuple(f"logit_{i}" for i in range(10))


@dataclass
class Evaluation:
    dataset: str
    conditions: tuple
    labels: np.ndarray
    predictions: dict
    logits: dict
    metadata: dict


def sha256_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def require_hash(value, name):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{name}: expected a lowercase SHA-256")
    return value


def hash_map(values, name, keys=None):
    if not isinstance(values, dict) or not values or (keys is not None and set(values) != set(keys)):
        raise ValueError(f"{name}: missing or unexpected fingerprint keys")
    return {key: require_hash(value, f"{name}/{key}") for key, value in values.items()}


def verified_file(root, path, digest):
    source = root / path
    if sha256_file(source) != require_hash(digest, path):
        raise ValueError(f"{path}: file SHA-256 mismatch")
    return source


def load_labels(root, manifest, dataset, n_images, conditions):
    spec = manifest["labels"]
    raw = np.load(verified_file(root, spec["path"], spec["sha256"]), allow_pickle=False)
    slices = 5 if dataset == "cifar10_c" else 1
    if raw.shape != (slices * n_images,) or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError("label array has unexpected shape or dtype")
    if np.any((raw < 0) | (raw >= len(CLASSES))):
        raise ValueError("label array contains an invalid CIFAR class")
    labels = raw.astype(np.uint8).reshape(slices, n_images)
    if any(np.any(np.bincount(row, minlength=10) != n_images // 10) for row in labels):
        raise ValueError("label array does not have the expected per-class balance")
    if dataset == "cifar10_c":
        if not np.all(labels == labels[0]):
            raise ValueError("CIFAR-10-C severity slices do not share the same ordered labels")
        return labels[[int(condition[-1]) - 1 for condition in conditions]]
    return np.broadcast_to(labels, (len(conditions), n_images))


def read_run(root, run, dataset, conditions, labels):
    seed = run["seed"]
    n_conditions, n_images = labels.shape
    predictions = {model: np.full((n_conditions, n_images), 255, dtype=np.uint8)
                   for model in MODELS}
    logits = {}
    logit_layout = {}
    indices = {name: i for i, name in enumerate(conditions)}
    for name, digest in hash_map(run["prediction_files"], f"seed {seed} prediction_files").items():
        source = verified_file(root, name, digest)
        with source.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames or []
            has_logits = set(LOGIT_FIELDS).issubset(fields)
            if (len(fields) != len(set(fields)) or not ROW_FIELDS.issubset(fields)
                    or (set(LOGIT_FIELDS).intersection(fields) and not has_logits)):
                raise ValueError(f"{name}: invalid prediction header or partial logits")
            for line, row in enumerate(reader, 2):
                try:
                    model = row["model"]
                    raw_seed = row["seed"].strip().lower()
                    expected_seed = ("", "na", "n/a") if model in TEACHERS else (str(seed),)
                    if row["dataset"] != dataset or raw_seed not in expected_seed:
                        raise ValueError("wrong dataset or model seed")
                    i, j = indices[row["condition"]], int(row["image_id"])
                    label, prediction = int(row["label"]), int(row["prediction"])
                    if not 0 <= j < n_images or not 0 <= prediction < len(CLASSES):
                        raise ValueError("image_id or prediction out of range")
                    if label != labels[i, j]:
                        raise ValueError(f"label mismatch for image {j} in {row['condition']}")
                    if predictions[model][i, j] != 255:
                        raise ValueError(f"duplicate {model}/{row['condition']}/{j}")
                    if logit_layout.setdefault(model, has_logits) != has_logits:
                        raise ValueError(f"inconsistent logit coverage for {model}")
                    predictions[model][i, j] = prediction
                    if has_logits and dataset == "cifar10.1_v6":
                        values = [float(row[field]) for field in LOGIT_FIELDS]
                        if not all(np.isfinite(values)) or values[prediction] != max(values):
                            raise ValueError(f"non-finite logits or argmax mismatch for {model}")
                        if model not in logits:
                            logits[model] = np.empty((n_conditions, n_images, 10), dtype=np.float64)
                        logits[model][i, j] = values
                except (AttributeError, KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"{name}:{line}: {error}") from error
    for model, values in predictions.items():
        missing = np.argwhere(values == 255)
        if len(missing):
            i, j = missing[0]
            raise ValueError(f"seed {seed}: {len(missing)} missing {model} predictions, "
                             f"first {conditions[i]}/{j}")
    return predictions, logits


def load_evaluation(path, *, test=False):
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    dataset = manifest["dataset"]
    n_images, conditions = DATASETS[dataset]
    if manifest["schema_version"] != 1 or tuple(manifest["class_names"]) != CLASSES:
        raise ValueError("invalid schema version or CIFAR class order")
    if test:
        n_images = manifest["n_images"]
        if n_images < 10 or n_images % 10:
            raise ValueError("synthetic input must have balanced classes")
    if manifest["n_images"] != n_images:
        raise ValueError(f"{dataset}: expected {n_images} original images per condition")

    root = path.resolve().parent
    labels = load_labels(root, manifest, dataset, n_images, conditions)
    runs = sorted(manifest["runs"], key=lambda run: run["seed"])
    if tuple(run["seed"] for run in runs) != SEEDS:
        raise ValueError(f"expected one run for each of seeds {SEEDS}")
    predictions, logits = {}, {}
    reference = None
    checkpoints = {}
    for run in runs:
        seed = run["seed"]
        if len(run["conditions"]) != len(conditions) or set(run["conditions"]) != set(conditions):
            raise ValueError(f"seed {seed}: unexpected or repeated conditions")
        data_hashes = hash_map(run["dataset_sha256"], f"seed {seed} dataset", DATA_FILES[dataset])
        if (dataset in {"cifar10.1_v6", "cifar10_c"}
                and data_hashes.get("labels") != manifest["labels"]["sha256"]):
            raise ValueError(f"seed {seed}: label file does not match dataset fingerprint")
        view_hashes = hash_map(run["view_sha256"], f"seed {seed} views", conditions)
        order_hash = require_hash(run["image_order_sha256"], f"seed {seed} original image order")
        code_hashes = hash_map(run["source_sha256"], f"seed {seed} code")
        if dataset != "cifar10_c" and code_hashes.get("dda_corruptions.py") is None:
            raise ValueError(f"seed {seed}: missing corruption renderer fingerprint")
        models = hash_map(run["checkpoint_sha256"], f"seed {seed} checkpoints", MODELS)
        selection = hash_map(run["selected_checkpoint_sha256"], f"seed {seed} training selection", STUDENTS)
        if any(models[model] != selection[model] for model in STUDENTS):
            raise ValueError(f"seed {seed}: evaluation weight differs from selected training weight")
        view_seed = run["view_seed"]
        if view_seed != (None if dataset == "cifar10_c" else 42):
            raise ValueError(f"seed {seed}: incorrect evaluation view seed")
        shared = {
            "dataset_sha256": data_hashes, "image_order_sha256": order_hash,
            "view_sha256": view_hashes, "renderer_sha256": code_hashes.get("dda_corruptions.py"),
            "teacher_sha256": {model: models[model] for model in TEACHERS},
        }
        if reference is None:
            reference = shared
        for name, value in shared.items():
            if reference[name] != value:
                if name == "view_sha256":
                    name += ": " + ", ".join(c for c in conditions if reference[name][c] != value[c])
                raise ValueError(f"seed {seed}: cross-run fingerprint mismatch in {name}")
        predictions[seed], logits[seed] = read_run(root, run, dataset, conditions, labels)
        for model in TEACHERS:
            if not np.array_equal(predictions[seed][model], predictions[42][model]):
                raise ValueError(f"seed {seed}: shared teacher predictions differ for {model}")
        checkpoints[seed] = models

    return Evaluation(dataset, conditions, labels, predictions, logits, {
        "manifest_sha256": sha256_file(path), "n_images": n_images, "n_conditions": len(conditions),
        "conditions": conditions, "seeds": SEEDS, "checkpoint_sha256": checkpoints,
        "source_sha256": {run["seed"]: run["source_sha256"] for run in runs},
        "prediction_files": {run["seed"]: run["prediction_files"] for run in runs},
        "logits_available": {seed: sorted(logits[seed]) for seed in SEEDS},
        **reference,
    })
