"""Reload checkpoints and export aligned predictions.

Output rows use the group-agreed key columns
(dataset / image_id / condition / model / seed) together with the true label,
predicted class and all ten class logits, so downstream analysis can merge
files by image_id and recompute any statistic from the raw logits.
"""

from __future__ import annotations

import csv
from pathlib import Path

import torch

from dda_config import GROUP_TEACHERS, OUTPUT_ROOT
from dda_data import device_images
from dda_train import load_student_for_inference


def export_predictions(checkpoint_path: str, loader, model_name: str, seed: int,
                       condition: str = "clean", dataset: str = "cifar10_train",
                       device: str = "cuda", output_path: Path | None = None):
    model, config, _history = load_student_for_inference(checkpoint_path, device)
    expected_name = next((group for group, teacher in GROUP_TEACHERS.items()
                          if teacher == config["teacher_key"]), None)
    if config["seed"] != seed or expected_name != model_name:
        raise ValueError("prediction model name and seed must match the checkpoint")

    if output_path is None:
        output_path = OUTPUT_ROOT / f"predictions_{model_name}_seed{seed}_{condition}.csv"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    header = (["dataset", "image_id", "condition", "model", "seed", "label",
               "prediction"] + [f"logit_{i}" for i in range(10)])
    rows = 0
    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        with torch.inference_mode():
            for images, labels, image_ids in loader:
                logits = model(device_images(images, device)).cpu()
                if not torch.isfinite(logits).all():
                    raise ValueError("non-finite student logits")
                preds = logits.argmax(1).tolist()
                for image_id, label, pred, scores in zip(image_ids.tolist(), labels.tolist(),
                                                           preds, logits.tolist()):
                    writer.writerow([
                        dataset, image_id, condition, model_name, seed, label, pred, *scores,
                    ])
                    rows += 1
    return output_path, rows
