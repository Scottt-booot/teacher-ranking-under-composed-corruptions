"""Shared CE/KD training, validation, and checkpoint recovery."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
import torch.nn.functional as F

from dda_config import (CHECKPOINT_ROOT, INITIAL_LR, KD_ALPHA, KD_TEMPERATURE,
                        MOMENTUM, WEIGHT_DECAY)
from dda_corruptions import SINGLE_CONDITIONS, VALIDATION_CONDITIONS
from dda_data import device_images
from dda_student import resnet20


@dataclass
class RunConfig:
    run_name: str
    mode: str
    seed: int
    epochs: int
    batch_size: int
    teacher_key: str | None = None
    temperature: float = KD_TEMPERATURE
    kd_alpha: float = KD_ALPHA


def kd_terms(student_logits, teacher_logits, labels, temperature):
    log_p_s = F.log_softmax(student_logits / temperature, dim=1)
    p_t = F.softmax(teacher_logits / temperature, dim=1)
    ce = F.cross_entropy(student_logits, labels)
    kd = F.kl_div(log_p_s, p_t, reduction="batchmean") * temperature ** 2
    return ce, kd


def kd_loss(student_logits, teacher_logits, labels, temperature, alpha):
    ce, kd = kd_terms(student_logits, teacher_logits, labels, temperature)
    return (1 - alpha) * ce + alpha * kd


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=device)
    total = 0
    for images, labels, _ids in loader:
        logits = model(device_images(images, device))
        correct += (logits.argmax(1) == labels.to(device, non_blocking=True)).sum()
        total += labels.numel()
    if total == 0:
        raise ValueError("validation loader is empty")
    return correct.item(), total


def validation_metrics(model, loaders, device):
    counts = {name: evaluate(model, loaders[name], device) for name in VALIDATION_CONDITIONS}
    total = counts["clean"][1]
    if any(size != total for _, size in counts.values()):
        raise ValueError("validation conditions must share the same image IDs")
    clean = counts["clean"][0]
    singles = sum(counts[name][0] for name in SINGLE_CONDITIONS)
    n = len(SINGLE_CONDITIONS)
    # Integer comparison makes mathematically tied epochs retain the earlier one.
    rank = n * clean + singles
    return rank, {
        "val_acc": clean / total,
        "mean_single_val_acc": singles / (n * total),
        "val_score": rank / (2 * n * total),
        "val_by_condition": {name: correct / total for name, (correct, _) in counts.items()},
    }


def _atomic_save(state, path):
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        torch.save(state, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def start_student(seed, device):
    torch.manual_seed(seed)
    return resnet20().to(device)


def train_run(config: RunConfig, train_loader, val_loader, teacher=None,
              device="cuda", checkpoint_dir=CHECKPOINT_ROOT, resume_path=None,
              *, protocol=None):
    if config.mode not in ("ce", "kd") or (config.mode == "kd") != (teacher is not None):
        raise ValueError("CE uses no teacher and KD requires its assigned teacher")
    if set(val_loader) != set(VALIDATION_CONDITIONS):
        raise ValueError("checkpoint selection requires clean and all 12 single views")
    if config.epochs < 1 or config.batch_size != train_loader.batch_size:
        raise ValueError("invalid epoch budget or batch size")
    if teacher is not None:
        teacher.eval().requires_grad_(False)

    model = start_student(config.seed, device)
    optimizer = torch.optim.SGD(model.parameters(), lr=INITIAL_LR, momentum=MOMENTUM,
                                weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    run_config = asdict(config)
    start_epoch = 0
    history, save_times = [], []
    best = None
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    last_path = checkpoint_dir / f"{config.run_name}_last.pt"
    best_path = checkpoint_dir / f"{config.run_name}_best.pt"

    if resume_path is not None:
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
        if (state.get("format") != 2 or state["config"] != run_config
                or state["protocol"] != protocol):
            raise ValueError("resume requires a matching run configuration and protocol")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = state["epoch"] + 1
        history = state["history"]
        best = state["best"]
        _atomic_save({**best, "config": run_config, "history": history[:best["epoch"] + 1]},
                     best_path)
    elif last_path.exists() or best_path.exists():
        raise FileExistsError(f"run output exists in {checkpoint_dir}; use resume or a new run")

    for epoch in range(start_epoch, config.epochs):
        train_loader.dataset.epoch = epoch
        model.train()
        t0 = perf_counter()
        totals = torch.zeros(3, device=device)
        correct = torch.zeros((), dtype=torch.long, device=device)
        seen = 0
        for images, labels, _ids in train_loader:
            images = device_images(images, device)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            if teacher is None:
                ce = loss = F.cross_entropy(logits, labels)
                kd = totals.new_zeros(())
            else:
                with torch.no_grad():
                    teacher_logits = teacher(images)
                ce, kd = kd_terms(logits, teacher_logits, labels, config.temperature)
                loss = (1 - config.kd_alpha) * ce + config.kd_alpha * kd
            loss.backward()
            optimizer.step()
            count = labels.numel()
            totals += torch.stack((loss.detach(), ce.detach(), kd.detach())) * count
            correct += (logits.detach().argmax(1) == labels).sum()
            seen += count

        if seen == 0:
            raise ValueError("training loader is empty")
        train_loss, train_ce, train_kd = (totals / seen).tolist()
        train_acc = correct.item() / seen
        if not isfinite(train_loss):
            raise ValueError(f"non-finite training loss in epoch {epoch + 1}")
        train_seconds = perf_counter() - t0
        t0 = perf_counter()
        rank, metrics = validation_metrics(model, val_loader, device)
        record = {
            "epoch": epoch + 1,
            "lr": optimizer.param_groups[0]["lr"],
            "updates": len(train_loader),
            "train_acc": train_acc,
            "train_loss": train_loss,
            "train_ce": train_ce,
            "train_scaled_kl": train_kd if teacher is not None else None,
            "train_seconds": train_seconds,
            "validation_seconds": perf_counter() - t0,
            **metrics,
        }
        history.append(record)
        scheduler.step()
        improved = best is None or rank > best["rank"]
        if improved:
            best = {"model": deepcopy(model.state_dict()), "epoch": epoch,
                    "rank": rank, "val_score": metrics["val_score"]}

        t0 = perf_counter()
        _atomic_save({"format": 2, "model": model.state_dict(),
                      "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                      "epoch": epoch, "best": best, "history": history,
                      "config": run_config, "protocol": protocol}, last_path)
        if improved:
            _atomic_save({**best, "config": run_config, "history": history}, best_path)
        save_times.append(perf_counter() - t0)
        print(f"[{config.run_name}] epoch {record['epoch']} loss {train_loss:.4f} "
              f"val_score {metrics['val_score']:.4f} "
              f"train {train_seconds:.2f}s val {record['validation_seconds']:.2f}s "
              f"save {save_times[-1]:.2f}s", flush=True)

    return model, {"best_score": best["val_score"], "best_epoch": best["epoch"] + 1,
                   "history": history, "save_seconds_this_process": save_times,
                   "best_path": str(best_path), "last_path": str(last_path)}


def load_student_for_inference(path, device="cuda"):
    """Load either the current checkpoint format or original smoke weights."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = resnet20().to(device)
    model.load_state_dict(state["model"])
    return model.eval(), state["config"], state.get("history", [])
