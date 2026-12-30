"""Run the paired smoke, full-epoch probe, paired pilot, or formal groups."""

import argparse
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

from dda_config import (BATCH_SIZE, DEV_EPOCHS, FORMAL_EPOCHS, FORMAL_SEEDS,
                        GROUP_TEACHERS, OUTPUT_ROOT, PAIR_SEED, SPLIT_SEED,
                        VALIDATION_VIEW_SEED)
from dda_data import build_loaders, device_images
from dda_predict import export_predictions
from dda_teachers import load_teacher, sha256_file, verify_teacher
from dda_train import RunConfig, start_student, train_run


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "probe", "pilot", "formal"))
    parser.add_argument("--group", choices=tuple(GROUP_TEACHERS))
    parser.add_argument("--seed", type=int, choices=FORMAL_SEEDS, default=PAIR_SEED)
    parser.add_argument("--epochs", type=int, help="shared pilot epoch budget")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--tag", default="v1", help="distinct output directory suffix")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--download-cifar", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.stage == "pilot":
        if args.epochs is None or not 1 <= args.epochs < FORMAL_EPOCHS:
            parser.error("pilot requires a shared --epochs budget from 1 to 199")
        if args.seed != PAIR_SEED:
            parser.error("the paired pilot uses seed 42")
    elif args.epochs is not None:
        parser.error("--epochs is used only for a pilot")
    if args.workers < 0 or not args.tag.replace("-", "").replace("_", "").isalnum():
        parser.error("use nonnegative workers and a tag with letters, digits, hyphens or underscores")
    return args


def array_hash(arrays):
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(array.tobytes())
    return digest.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    use_cuda = args.device == "cuda"
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the selected Python environment")

    run_root = OUTPUT_ROOT / f"{args.stage}_seed{args.seed}_{args.tag}"
    run_root.mkdir(parents=True, exist_ok=True)
    epochs = {"smoke": DEV_EPOCHS, "probe": 1, "pilot": args.epochs,
              "formal": FORMAL_EPOCHS}[args.stage]
    groups = (args.group,) if args.group else tuple(GROUP_TEACHERS)
    if not args.resume and any((run_root / group).exists() for group in groups):
        raise FileExistsError(f"group output already exists in {run_root}; use --resume or --tag")

    t0 = perf_counter()
    train, val = build_loaders(args.seed, dev=args.stage == "smoke",
                               num_workers=args.workers, pin_memory=use_cuda,
                               download=args.download_cifar)
    bank_seconds = perf_counter() - t0
    val_ids = val["clean"].dataset.image_ids
    sample_batch = next(iter(train))
    initial = start_student(args.seed, "cpu")
    project = Path(__file__).parent
    source_files = sorted([*project.glob("dda_*.py"), Path(__file__)])
    protocol = {
        "stage": args.stage, "seed": args.seed, "epochs": epochs,
        "batch_size": BATCH_SIZE, "split_seed": SPLIT_SEED,
        "validation_view_seed": VALIDATION_VIEW_SEED,
        "train_size": len(train.dataset), "val_size": len(val_ids),
        "train_ids_sha256": array_hash([train.dataset.image_ids]),
        "val_ids_sha256": array_hash([val_ids]),
        "first_train_batch_sha256": array_hash(tensor.numpy() for tensor in sample_batch),
        "initial_student_sha256": array_hash(tensor.numpy() for tensor in initial.state_dict().values()),
        "student_parameters": sum(p.numel() for p in initial.parameters()),
        "validation_views_sha256": {
            name: array_hash([loader.dataset.images]) for name, loader in val.items()
        },
        "source_sha256": {path.name: sha256_file(path) for path in source_files},
        "device": torch.cuda.get_device_name() if use_cuda else "cpu",
        "cuda_version": torch.version.cuda,
        "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
        "pillow": PIL.__version__, "libjpeg": features.version_codec("jpg"),
        "numpy": np.__version__, "python": platform.python_version(),
    }
    print(f"Prepared {len(train.dataset)} train and {len(val_ids)} validation IDs "
          f"x {len(val)} conditions in {bank_seconds:.2f}s", flush=True)

    for group in groups:
        group_dir = run_root / group
        group_dir.mkdir(exist_ok=args.resume)
        teacher_key = GROUP_TEACHERS[group]
        teacher = teacher_info = None
        if use_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        if teacher_key:
            teacher, teacher_info = load_teacher(teacher_key, args.device)
            fixed_image, _, fixed_ids = next(iter(val["clean"]))
            fixed_image = device_images(fixed_image[:16], args.device)
            teacher_info.update(verify_teacher(teacher, fixed_image))
            teacher_info["probe_image_ids"] = fixed_ids[:16].tolist()
        run_protocol = {**protocol, "teacher": teacher_info}
        manifest = {**run_protocol, "command": sys.argv, "num_workers": args.workers,
                    "data_and_view_bank_seconds": bank_seconds}
        last_path = group_dir / f"{group}_last.pt"
        resume = last_path if args.resume and last_path.is_file() else None
        config = RunConfig(group, "kd" if teacher_key else "ce", args.seed,
                           epochs, BATCH_SIZE, teacher_key)

        if resume is None:
            np.savez(group_dir / "split_ids.npz", train=train.dataset.image_ids, val=val_ids)
            write_json(group_dir / "manifest.json", manifest)
        student, summary = train_run(config, train, val, teacher=teacher, device=args.device,
                                     checkpoint_dir=group_dir, resume_path=resume,
                                     protocol=run_protocol)
        if use_cuda:
            summary["peak_cuda_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
            summary["peak_cuda_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
        del teacher, student
        metrics_path = group_dir / "metrics.json"
        if summary["save_seconds_this_process"] or not metrics_path.exists():
            write_json(metrics_path, summary)
        if args.stage != "probe":
            for condition, loader in val.items():
                export_predictions(summary["best_path"], loader, group, args.seed,
                                   condition=condition, dataset="cifar10_val", device=args.device,
                                   output_path=group_dir / "predictions" / f"{condition}.csv")
        print(f"Output: {group_dir}", flush=True)


if __name__ == "__main__":
    main()
