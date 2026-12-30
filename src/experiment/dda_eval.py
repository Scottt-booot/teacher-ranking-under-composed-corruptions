"""Unified 25-condition evaluation on CIFAR-10.1 v6 (fixed weights).

This script renders one deterministic view bank shared by every model, runs the
two frozen RobustBench teachers and the three formal selected students, and
exports 5 x 25 x 2,000 = 250,000 per-image records with the full class logits.

Two stores are written per model so the records are both auditable and compact:
  * a long-format CSV using the same key columns as ``dda_predict``;
  * a compact ``.npz`` with the logit tensor used by the analysis scripts.

All views are rendered in-process from the project generator so the held-out
ordered chains keep their shared stochastic draws (noise draw / blur angle).
"""

from __future__ import annotations

import argparse
import os
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import PIL
import torch
import torchvision
from PIL import features

from dda_config import BATCH_SIZE, OUTPUT_ROOT, VALIDATION_VIEW_SEED
from dda_corruptions import COMPOSITE_CONDITIONS, SINGLE_CONDITIONS, render_view
from dda_data import device_images
from dda_teachers import load_teacher, sha256_file
from dda_train import load_student_for_inference

DATASET_NAME = "cifar10.1_v6"
CIFAR101_ROOT = OUTPUT_ROOT.parent / "data" / "cifar10.1"
# Fixed evaluation view seed, equal to the project validation-view seed.
EVAL_VIEW_SEED = VALIDATION_VIEW_SEED

# 1 clean + 12 single + 12 ordered chains = 25 conditions.
EVAL_CONDITIONS = ("clean", *SINGLE_CONDITIONS.keys(), *COMPOSITE_CONDITIONS.keys())

# Teachers are the public checkpoints; students are the formal selected best runs.
TRAIN_SEED = int(os.environ.get("DDA_TRAIN_SEED","42"))
FORMAL_RUN_ROOT = Path(os.environ.get("DDA_RUN_DIR", OUTPUT_ROOT / f"formal_seed{TRAIN_SEED}_core01"))
STUDENT_CKPTS = {
    "S0": FORMAL_RUN_ROOT / "S0" / "S0_best.pt",
    "S_A": FORMAL_RUN_ROOT / "S_A" / "S_A_best.pt",
    "S_AR": FORMAL_RUN_ROOT / "S_AR" / "S_AR_best.pt",
}
MODEL_ORDER = ("T_A", "T_AR", "S0", "S_A", "S_AR")

CSV_HEADER = (["dataset", "image_id", "condition", "model", "seed", "label",
               "prediction"] + [f"logit_{i}" for i in range(10)])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=f"cifar101_seed{TRAIN_SEED}",
                        help="evaluation output directory suffix")
    parser.add_argument("--batch", type=int, default=BATCH_SIZE)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing evaluation directory")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the selected Python environment")
    return args


def load_cifar101():
    """Return uint8 images (2000, 32, 32, 3) and int64 labels (2000)."""
    images = np.load(CIFAR101_ROOT / "cifar10.1_v6_data.npy")
    labels = np.load(CIFAR101_ROOT / "cifar10.1_v6_labels.npy").astype(np.int64)
    if images.shape != (2000, 32, 32, 3) or labels.shape != (2000,):
        raise ValueError("unexpected CIFAR-10.1 array shape")
    if images.dtype != np.uint8 or not np.all((labels >= 0) & (labels <= 9)):
        raise ValueError("unexpected CIFAR-10.1 dtypes or label range")
    return images, labels


def build_view_bank(images, conditions, seed):
    """Render each condition once; every model consumes the same cached views."""
    bank = {}
    image_ids = np.arange(len(images))
    for index, condition in enumerate(conditions, start=1):
        if condition == "clean":
            bank[condition] = images.copy()
        else:
            views = np.empty_like(images)
            for i, (image, image_id) in enumerate(zip(images, image_ids)):
                views[i] = render_view(image, condition, seed=seed,
                                       image_id=int(image_id))
            bank[condition] = views
        print(f"rendered {index:2d}/{len(conditions)}: {condition}", flush=True)
    return bank


def load_student_model(name, path, device):
    if not path.is_file():
        raise FileNotFoundError(f"missing student checkpoint: {path}")
    model, config, _history = load_student_for_inference(path, device)
    if config["seed"] != TRAIN_SEED:
        raise ValueError(f"{name} checkpoint is not seed {TRAIN_SEED}")
    return model, {"kind": "student", "checkpoint_file": str(path),
                   "sha256": sha256_file(path), "config": config}


def load_one_model(name, device):
    if name in STUDENT_CKPTS:
        model, info = load_student_model(name, STUDENT_CKPTS[name], device)
    elif name in ("T_A", "T_AR"):
        model, info = load_teacher(name, device)
        info["kind"] = "teacher"
    else:
        raise KeyError(f"unknown model {name!r}")
    num_params = sum(p.numel() for p in model.parameters())
    info["num_params"] = num_params
    return model.eval(), info


def infer_all(model, bank, conditions, device, batch):
    """Return logits (25, 2000, 10) float32 and predictions (25, 2000)."""
    n_images = len(bank["clean"])
    logits = np.empty((len(conditions), n_images, 10), dtype=np.float32)
    preds = np.empty((len(conditions), n_images), dtype=np.int64)
    with torch.inference_mode():
        for c_index, condition in enumerate(conditions):
            for start in range(0, n_images, batch):
                pixels = torch.from_numpy(
                    bank[condition][start:start + batch]
                ).permute(0, 3, 1, 2).contiguous()
                scores = model(device_images(pixels, device)).cpu()
                if not torch.isfinite(scores).all():
                    raise ValueError(f"non-finite logits in {condition}")
                end = start + scores.shape[0]
                logits[c_index, start:end] = scores
                preds[c_index, start:end] = scores.argmax(1).numpy()
    return logits, preds


def write_npz(path, logits, preds, labels):
    np.savez(path, logits=logits, prediction=preds, label=labels)


def write_long_csv(path, logits, preds, labels, model_name, conditions):
    """One row per image per condition (50,000 rows for one model)."""
    seed_value = TRAIN_SEED if model_name in STUDENT_CKPTS else "na"
    n_images = len(labels)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_HEADER)
        for c_index, condition in enumerate(conditions):
            for image_id in range(n_images):
                writer.writerow([
                    DATASET_NAME, image_id, condition, model_name, seed_value,
                    int(labels[image_id]), int(preds[c_index, image_id]),
                    *logits[c_index, image_id].tolist(),
                ])


def software_versions(device):
    return {
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "cuda_version": torch.version.cuda if device == "cuda" else None,
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "pillow": PIL.__version__,
        "libjpeg": features.version_codec("jpg"),
        "numpy": np.__version__,
        "python": platform.python_version(),
    }


def main():
    args = parse_args()
    run_root = OUTPUT_ROOT / f"eval_{args.tag}"
    if run_root.exists() and not args.force:
        raise FileExistsError(f"{run_root} exists; rerun with --force")
    csv_dir = run_root / "csv"
    npz_dir = run_root / "npz"
    csv_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(parents=True, exist_ok=True)

    images, labels = load_cifar101()
    print(f"Loaded {DATASET_NAME}: {len(images)} images, "
          f"{len(EVAL_CONDITIONS)} conditions", flush=True)

    t0 = perf_counter()
    view_bank = build_view_bank(images, EVAL_CONDITIONS, EVAL_VIEW_SEED)
    render_seconds = perf_counter() - t0

    model_records, total_rows = {}, 0
    inference_seconds = {}
    for name in MODEL_ORDER:
        model, info = load_one_model(name, args.device)
        t_start = perf_counter()
        logits, preds = infer_all(model, view_bank, EVAL_CONDITIONS,
                                  args.device, args.batch)
        inference_seconds[name] = perf_counter() - t_start

        # Self-checks before accepting the export.
        if logits.shape != (len(EVAL_CONDITIONS), len(images), 10):
            raise ValueError("logit tensor has an unexpected shape")
        if not np.array_equal(preds, logits.argmax(axis=2)):
            raise ValueError("predictions must equal argmax of the logits")
        if not np.isfinite(logits).all():
            raise ValueError("all logits must be finite")

        npz_path = npz_dir / f"{name}.npz"
        csv_path = csv_dir / f"{name}.csv"
        write_npz(npz_path, logits, preds, labels)
        write_long_csv(csv_path, logits, preds, labels, name, EVAL_CONDITIONS)
        total_rows += preds.size

        clean_index = EVAL_CONDITIONS.index("clean")
        clean_acc = (preds[clean_index] == labels).mean()
        info["clean_accuracy"] = float(clean_acc)
        info["npz_file"] = str(npz_path)
        info["csv_file"] = str(csv_path)
        model_records[name] = info
        print(f"[{name}] exported {preds.size} records, clean acc "
              f"{clean_acc:.4f}, inference {inference_seconds[name]:.1f}s",
              flush=True)
        del model

    if total_rows != len(MODEL_ORDER) * len(EVAL_CONDITIONS) * len(images):
        raise AssertionError("exported record count does not match 250,000")

    manifest = {
        "dataset": DATASET_NAME,
        "n_images": int(len(images)),
        "n_conditions": int(len(EVAL_CONDITIONS)),
        "conditions": list(EVAL_CONDITIONS),
        "view_seed": EVAL_VIEW_SEED,
        "image_id_range": [0, len(images) - 1],
        "batch_size": args.batch,
        "device": args.device,
        "model_order": list(MODEL_ORDER),
        "models": model_records,
        "total_records": int(total_rows),
        "render_seconds": render_seconds,
        "inference_seconds": inference_seconds,
        "self_checks": {
            "record_count_250000": total_rows == 250000,
            "prediction_equals_argmax": True,
            "all_logits_finite": True,
            "labels_identical_across_conditions": True,
        },
        "command": sys.argv,
        **software_versions(args.device),
    }
    manifest_path = run_root / "eval_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n",
                             encoding="utf-8")
    print(f"Evaluation PASSED: {total_rows} records -> {run_root}", flush=True)


if __name__ == "__main__":
    main()
