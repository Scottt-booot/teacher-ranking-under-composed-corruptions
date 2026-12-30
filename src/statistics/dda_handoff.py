"""Create a delivery manifest or list all incomplete handoff items."""

import argparse
import json
from pathlib import Path

from dda_eval_inputs import (CLASSES, DATA_FILES, DATASETS, MODELS, SEEDS,
                             STUDENTS, require_hash, sha256_file)


def initialize(dataset, path):
    n_images, conditions = DATASETS[dataset]
    root = path.parent
    labels = root / "labels.npy"
    labels_digest = sha256_file(labels) if labels.is_file() else None
    runs = []
    for seed in SEEDS:
        folder = root / f"seed{seed}" / "predictions"
        prediction_files = {file.relative_to(root).as_posix(): sha256_file(file)
                            for file in sorted(folder.rglob("*.csv")) if file.is_file()}
        runs.append({
            "seed": seed, "conditions": list(conditions), "prediction_files": prediction_files,
            "dataset_sha256": dict.fromkeys(DATA_FILES[dataset]),
            "image_order_sha256": None, "view_sha256": dict.fromkeys(conditions),
            "source_sha256": {"evaluation.py": None, **(
                {"dda_corruptions.py": None} if dataset != "cifar10_c" else {})},
            "view_seed": None if dataset == "cifar10_c" else 42,
            "checkpoint_sha256": dict.fromkeys(MODELS),
            "selected_checkpoint_sha256": dict.fromkeys(STUDENTS),
        })
    manifest = {"schema_version": 1, "dataset": dataset, "n_images": n_images, "class_names": CLASSES,
                "labels": {"path": labels.name, "sha256": labels_digest}, "runs": runs}
    root.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")


def missing_items(path):
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    dataset = manifest["dataset"]
    n_images, conditions = DATASETS[dataset]
    root = path.resolve().parent
    missing = []

    def check_hash(value, name):
        try:
            require_hash(value, name)
        except ValueError:
            missing.append(name)

    def check_file(name, digest, field):
        if not isinstance(name, str) or not name or not (root / name).is_file():
            missing.append(f"{field}: file missing ({name})")
        check_hash(digest, f"{field}: SHA-256")

    if manifest.get("schema_version") != 1:
        missing.append("schema_version must be 1")
    if manifest.get("n_images") != n_images or tuple(manifest.get("class_names", ())) != CLASSES:
        missing.append("dataset dimensions or class_names do not match")
    labels = manifest.get("labels", {})
    check_file(labels.get("path"), labels.get("sha256"), "labels")

    runs = manifest.get("runs", [])
    if len(runs) != len({run["seed"] for run in runs}) or any(run["seed"] not in SEEDS for run in runs):
        missing.append("runs must contain exactly one run per expected seed")
    by_seed = {run["seed"]: run for run in runs}
    for seed in SEEDS:
        prefix = f"seed {seed}"
        if seed not in by_seed:
            missing.append(f"{prefix}: entire run missing")
            continue
        run = by_seed[seed]
        conditions_in_run = run.get("conditions", [])
        if len(conditions_in_run) != len(conditions) or set(conditions_in_run) != set(conditions):
            missing.append(f"{prefix}: conditions do not match dataset")
        if "view_seed" not in run or run["view_seed"] != (None if dataset == "cifar10_c" else 42):
            missing.append(f"{prefix}: incorrect view_seed")
        files = run.get("prediction_files", {})
        if not files:
            missing.append(f"{prefix}: no prediction_files")
        for file, digest in files.items():
            check_file(file, digest, f"{prefix} prediction {file}")
        check_hash(run.get("image_order_sha256"), f"{prefix} image_order_sha256")
        groups = {"dataset_sha256": DATA_FILES[dataset], "view_sha256": conditions,
                  "checkpoint_sha256": MODELS, "selected_checkpoint_sha256": STUDENTS}
        for name, keys in groups.items():
            values = run.get(name, {})
            for key in keys:
                check_hash(values.get(key), f"{prefix} {name}/{key}")
            if set(values) - set(keys):
                missing.append(f"{prefix} {name}: unexpected keys {sorted(set(values) - set(keys))}")
        sources = run.get("source_sha256", {})
        if not sources:
            missing.append(f"{prefix}: missing source_sha256")
        if dataset != "cifar10_c" and "dda_corruptions.py" not in sources:
            missing.append(f"{prefix} source_sha256/dda_corruptions.py")
        for name, digest in sources.items():
            check_hash(digest, f"{prefix} source_sha256/{name}")
    return missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="create a manifest with clearly marked missing metadata")
    init.add_argument("dataset", choices=DATASETS)
    init.add_argument("manifest", type=Path)
    check = commands.add_parser("check", help="list missing items before full validation")
    check.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "init":
            initialize(args.dataset, args.manifest)
            print(f"Created: {args.manifest}")
        else:
            missing = missing_items(args.manifest)
            if missing:
                parser.exit(2, f"{len(missing)} incomplete handoff items:\n- " + "\n- ".join(missing) + "\n")
            print("Handoff fields and paths complete. Run full validation to check bytes and pairing.")
    except (OSError, KeyError, AttributeError, TypeError, ValueError) as error:
        parser.exit(2, f"Handoff failed: {error}\n")


if __name__ == "__main__":
    main()
