"""Evaluate paired formal checkpoints on CIFAR-10 test or CIFAR-10-C.

Usage (from src/experiment):
    python evaluate_supplemental.py RUN_DIR cifar10_test [--view-seed 42]
    python evaluate_supplemental.py RUN_DIR cifar10_c --cifar10c-root PATH

This exports per-image logits and accuracy tables for the supplementary inference
handoff. Statistical comparisons and bootstrap summaries remain in the shared
analysis workflow.
"""

import argparse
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

from dda_config import DATA_ROOT, GROUP_TEACHERS, NUM_CLASSES, VALIDATION_VIEW_SEED
from dda_corruptions import COMPOSITE_CONDITIONS, SINGLE_CONDITIONS, render_view
from dda_data import device_images
from dda_teachers import load_teacher, sha256_file, verify_teacher
from dda_train import load_student_for_inference

STUDENTS = ("S0", "S_A", "S_AR")
TEACHERS = ("T_A", "T_AR")
MODELS = (*TEACHERS, *STUDENTS)
CIFAR_C_CORRUPTIONS = (
    "brightness", "contrast", "defocus_blur", "elastic_transform", "fog",
    "frost", "gaussian_noise", "glass_blur", "impulse_noise",
    "jpeg_compression", "motion_blur", "pixelate", "shot_noise", "snow",
    "zoom_blur",
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_models(run_dir, device):
    models, info = {}, {}
    probe = torch.zeros((16, 3, 32, 32), dtype=torch.uint8)
    for key in TEACHERS:
        model, teacher_info = load_teacher(key, device)
        teacher_info.update(verify_teacher(model, device_images(probe, device)))
        models[key], info[key] = model, teacher_info

    student_seed = None
    for group in STUDENTS:
        path = run_dir / group / f"{group}_best.pt"
        model, config, history = load_student_for_inference(path, device)
        if GROUP_TEACHERS[group] != config["teacher_key"]:
            raise ValueError(f"{path} has unexpected teacher {config['teacher_key']}")
        if student_seed is None:
            student_seed = config["seed"]
        elif config["seed"] != student_seed:
            raise ValueError("S0, S_A and S_AR must come from the same paired seed")
        models[group] = model
        info[group] = {
            "checkpoint": str(path), "sha256": sha256_file(path),
            "teacher_key": config["teacher_key"], "seed": config["seed"],
            "selected_epoch": (history[-1].get("epoch") if history else None),
        }
    return models, info, student_seed


@torch.inference_mode()
def predict(model, images, device, batch_size=500):
    logits = []
    for start in range(0, len(images), batch_size):
        batch = torch.from_numpy(np.array(images[start:start + batch_size], copy=True)).permute(0, 3, 1, 2).contiguous()
        output = model(device_images(batch, device)).float().cpu()
        if not torch.isfinite(output).all():
            raise ValueError("non-finite logits")
        logits.append(output.numpy())
    return np.concatenate(logits, axis=0)


def write_predictions(path, dataset, model, seed, condition, labels, logits):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "image_id", "condition", "model", "seed", "label", "prediction",
                         *(f"logit_{i}" for i in range(NUM_CLASSES))])
        for image_id, (label, row) in enumerate(zip(labels, logits)):
            writer.writerow([dataset, image_id, condition, model, seed, int(label), int(row.argmax()),
                             *(f"{value:.6f}" for value in row)])


def run_eval(run_dir, dataset_name, out, models, student_seed, labels, manifest, conditions):
    started = perf_counter()
    correct = {}
    for item in conditions:
        condition, images = item[:2]
        condition_labels = item[2] if len(item) > 2 else labels
        print(f"evaluating {dataset_name}/{condition} ({len(condition_labels)} images)", flush=True)
        for name in MODELS:
            logits = predict(models[name], images, manifest["device"])
            write_predictions(out / "predictions" / name / f"{condition}.csv",
                              dataset_name, name, student_seed if name in STUDENTS else "",
                              condition, condition_labels, logits)
            correct[name, condition] = logits.argmax(1) == condition_labels

    accuracy_path = out / "accuracy.csv"
    with accuracy_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "condition", "accuracy", "correct", "images"])
        for name in MODELS:
            for item in conditions:
                condition = item[0]
                values = correct[name, condition]
                writer.writerow([name, condition, f"{values.mean():.4f}", int(values.sum()), len(values)])
    manifest.update({"models": manifest["models"], "student_seed": student_seed,
                     "condition_count": len(conditions),
                     "images_per_condition": {condition: len(correct[MODELS[0], condition])
                                              for condition, *_ in conditions},
                     "accuracy_csv": str(accuracy_path), "elapsed_seconds": round(perf_counter() - started, 2)})
    with (out / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    print(f"wrote {accuracy_path}; elapsed {manifest['elapsed_seconds']:.1f}s", flush=True)


def cifar10_test_conditions(view_seed):
    dataset = torchvision.datasets.CIFAR10(root=str(DATA_ROOT / "cifar10"), train=False, download=False)
    images = np.asarray(dataset.data, dtype=np.uint8)
    labels = np.asarray(dataset.targets, dtype=np.int64)
    test_batch = DATA_ROOT / "cifar10" / "cifar-10-batches-py" / "test_batch"
    data_info = {"root": str(DATA_ROOT / "cifar10"), "test_batch_sha256": sha256_file(test_batch),
                 "images": len(labels), "per_class": np.bincount(labels, minlength=NUM_CLASSES).tolist()}
    conditions = []
    all_conditions = ("clean", *SINGLE_CONDITIONS, *COMPOSITE_CONDITIONS)
    ids = np.arange(len(images))
    for condition in all_conditions:
        if condition == "clean":
            views = images
        else:
            views = np.stack([render_view(img, condition, seed=view_seed, image_id=int(i))
                              for img, i in zip(images, ids)])
        conditions.append((condition, views))
    return labels, data_info, conditions, all_conditions


def cifar10c_conditions(root):
    root = Path(root)
    labels_path = root / "labels.npy"
    labels = np.load(labels_path, allow_pickle=False).astype(np.int64)
    if labels.shape != (50000,) or not np.array_equal(np.bincount(labels, minlength=NUM_CLASSES),
                                                       np.full(NUM_CLASSES, 5000)):
        raise ValueError("CIFAR-10-C labels must contain 50,000 entries balanced across 10 classes")
    data_info = {"root": str(root), "labels_sha256": sha256_file(labels_path),
                 "labels_file": str(labels_path), "images_per_corruption": 50000}
    conditions = []
    for corruption in CIFAR_C_CORRUPTIONS:
        path = root / f"{corruption}.npy"
        images = np.load(path, mmap_mode="r", allow_pickle=False)
        if images.shape != (50000, 32, 32, 3) or images.dtype != np.uint8:
            raise ValueError(f"unexpected CIFAR-10-C array {path}: {images.shape} {images.dtype}")
        data_info.setdefault("files", {})[path.name] = {"sha256": sha256_file(path), "shape": list(images.shape),
                                                         "dtype": str(images.dtype)}
        for severity in range(1, 6):
            start = (severity - 1) * 10000
            conditions.append((f"{corruption}_s{severity}", images[start:start + 10000],
                               labels[start:start + 10000]))
    return labels, data_info, conditions


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("dataset", choices=("cifar10_test", "cifar10_c"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cifar10c-root", type=Path, default=DATA_ROOT / "cifar10_c" / "hf_mirror")
    parser.add_argument("--view-seed", type=int, default=VALIDATION_VIEW_SEED)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    default_out = args.run_dir / ("eval_cifar10_test" if args.dataset == "cifar10_test" else "eval_cifar10_c")
    out = args.out or default_out
    out.mkdir(parents=True, exist_ok=True)
    models, model_info, student_seed = load_models(args.run_dir, args.device)
    if args.dataset == "cifar10_test":
        labels, data_info, conditions, condition_names = cifar10_test_conditions(args.view_seed)
        data_name = "cifar10_test"
        manifest = {"dataset": data_name, "data": data_info, "view_seed": args.view_seed,
                    "conditions": list(condition_names), "models": model_info, "device": args.device}
    else:
        labels, data_info, conditions = cifar10c_conditions(args.cifar10c_root)
        data_name = "cifar10_c"
        manifest = {"dataset": data_name, "data": data_info, "view_seed": None,
                    "corruptions": list(CIFAR_C_CORRUPTIONS), "severities": [1, 2, 3, 4, 5],
                    "conditions": [item[0] for item in conditions], "models": model_info,
                    "device": args.device,
                    "mirror": "https://huggingface.co/datasets/YashP54/cifar10-c",
                    "mirror_revision": "cbef5b325d19fa3ca90402197b6c56c0628245d7",
                    "upstream": "https://zenodo.org/records/2535967"}
    manifest.update({"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
                     "torchvision": torchvision.__version__, "pillow": PIL.__version__})
    run_eval(args.run_dir, data_name, out, models, student_seed, labels, manifest, conditions)


if __name__ == "__main__":
    main()
