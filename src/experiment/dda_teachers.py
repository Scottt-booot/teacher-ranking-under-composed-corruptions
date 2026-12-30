"""Teacher loading, provenance and freezing.

Teachers are PreActResNet-18 RobustBench checkpoints from Kireev et al.
(UAI 2022). We record the model identifier, checkpoint file and its SHA-256
hash so every run is auditable, then put the teacher in eval mode with all
parameters frozen and no gradient tracking.
"""

from __future__ import annotations

import hashlib
from importlib.metadata import distribution
from pathlib import Path

import torch

from dda_config import ROBUSTBENCH_ROOT, TEACHER_IDS


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_teacher(key: str, device: str | torch.device = "cuda"):
    """Load one teacher by config key (T_A / T_AR) and return (model, info)."""
    from robustbench.utils import load_model

    if key not in TEACHER_IDS:
        raise KeyError(f"unknown teacher {key!r}; expected one of {list(TEACHER_IDS)}")
    model_id = TEACHER_IDS[key]
    model = load_model(model_id, dataset="cifar10", threat_model="corruptions",
                       model_dir=str(ROBUSTBENCH_ROOT))
    model.to(device)
    freeze_teacher(model)

    checkpoint = ROBUSTBENCH_ROOT / "cifar10" / "corruptions" / f"{model_id}.pt"
    robustbench = distribution("robustbench")
    info = {
        "key": key,
        "robustbench_id": model_id,
        "checkpoint_file": str(checkpoint),
        "sha256": sha256_file(checkpoint),
        "robustbench_version": robustbench.version,
        "robustbench_direct_url": robustbench.read_text("direct_url.json"),
        "num_params": sum(p.numel() for p in model.parameters()),
    }
    return model, info


@torch.inference_mode()
def verify_teacher(model, images):
    if any(module.training for module in model.modules()):
        raise ValueError("teacher must stay in eval mode")
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError("teacher parameters must be frozen")
    first, second = model(images), model(images)
    if first.shape != (len(images), 10) or not torch.isfinite(first).all():
        raise ValueError("teacher must return finite logits for ten classes")
    torch.testing.assert_close(first, second, atol=1e-6, rtol=0)
    return {"logit_shape": list(first.shape),
            "max_repeat_logit_diff": (first - second).abs().max().item()}


def freeze_teacher(model: torch.nn.Module) -> None:
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
