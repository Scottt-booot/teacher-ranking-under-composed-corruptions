"""Offline checks for view pairing, training, recovery, and CSV alignment."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from dda_config import OUTPUT_ROOT
from dda_corruptions import COMPOSITE_CONDITIONS, VALIDATION_CONDITIONS, render_view
from dda_data import IndexedDataset, _stratified_split, make_train_loader, make_view_loaders
from dda_predict import export_predictions
from dda_teachers import verify_teacher
from dda_train import RunConfig, load_student_for_inference, start_student, train_run


class SimulatedInterruption(RuntimeError):
    pass


class InterruptibleDataset(IndexedDataset):
    stop_epoch = None

    def __getitem__(self, idx):
        if self.epoch == self.stop_epoch:
            raise SimulatedInterruption
        return super().__getitem__(idx)


def paired_visibility(train):
    for epoch in (0, 1):
        train.epoch = epoch
        serial = make_train_loader(train, batch_size=4, num_workers=0)
        parallel = make_train_loader(train, batch_size=4, num_workers=2)
        for left, right in zip(serial, parallel, strict=True):
            for first, second in zip(left, right, strict=True):
                torch.testing.assert_close(first, second, atol=0, rtol=0)
    train.epoch = 0


def check_resume(train, val, path):
    config = RunConfig("S0", "ce", 42, 3, 4)
    loader = make_train_loader(train, batch_size=config.batch_size)
    uninterrupted, reference = train_run(config, loader, val, device="cpu",
                                          checkpoint_dir=path / "reference")
    resume_dir = path / "resume"
    train.stop_epoch = 1
    try:
        train_run(config, loader, val, device="cpu", checkpoint_dir=resume_dir)
    except SimulatedInterruption:
        pass
    else:
        raise AssertionError("simulated interruption did not occur")
    train.stop_epoch = None
    resumed, recovered = train_run(config, loader, val, device="cpu", checkpoint_dir=resume_dir,
                                   resume_path=resume_dir / "S0_last.pt")
    for key, expected in uninterrupted.state_dict().items():
        torch.testing.assert_close(resumed.state_dict()[key], expected, atol=0, rtol=0)
    assert [row["lr"] for row in recovered["history"]] == [
        row["lr"] for row in reference["history"]
    ]
    assert recovered["best_epoch"] == reference["best_epoch"]
    assert recovered["best_epoch"] == max(
        reference["history"], key=lambda row: row["val_score"]
    )["epoch"]
    reloaded, _, _ = load_student_for_inference(recovered["last_path"], "cpu")
    images = next(iter(val["clean"]))[0].float() / 255
    with torch.inference_mode():
        torch.testing.assert_close(resumed.eval()(images), reloaded(images), atol=0, rtol=0)
    return recovered


def main():
    torch.set_num_threads(2)
    rng = np.random.default_rng(42)
    images = rng.integers(0, 256, (24, 32, 32, 3), dtype=np.uint8)
    labels = np.arange(24) % 10
    ids = np.arange(100, 124)
    train_ids, val_ids = _stratified_split(np.repeat(np.arange(10), 5000), 42)
    assert len(train_ids) == 45000 and len(val_ids) == 5000
    assert not np.intersect1d(train_ids, val_ids).size
    assert np.array_equal(np.bincount(val_ids // 5000), np.full(10, 500))

    for condition in (*VALIDATION_CONDITIONS, *COMPOSITE_CONDITIONS):
        first = render_view(images[0], condition, seed=42, image_id=100)
        second = render_view(images[0], condition, seed=42, image_id=100)
        assert first.shape == (32, 32, 3) and first.dtype == np.uint8
        assert np.array_equal(first, second)
    for name, reverse in (("noise_then_jpeg", "jpeg_then_noise"),
                          ("blur_then_pixelation", "pixelation_then_blur")):
        a = render_view(images[0], f"{name}_l2", seed=42, image_id=100)
        b = render_view(images[0], f"{reverse}_l2", seed=42, image_id=100)
        assert not np.array_equal(a, b)
    sequential_noise = render_view(
        render_view(images[0], "jpeg_l2", seed=42, image_id=100),
        "noise_l2", seed=42, image_id=100,
    )
    assert np.array_equal(sequential_noise, render_view(
        images[0], "jpeg_then_noise_l2", seed=42, image_id=100,
    ))

    train = InterruptibleDataset(images[:16], labels[:16], ids[:16], training_seed=42)
    val_set = IndexedDataset(images[16:], labels[16:], ids[16:])
    paired_visibility(train)
    val = make_view_loaders(val_set, batch_size=4)
    assert tuple(val) == VALIDATION_CONDITIONS
    teacher = start_student(123, "cpu").eval().requires_grad_(False)
    verify_teacher(teacher, next(iter(val["clean"]))[0].float() / 255)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT_ROOT) as temp:
        path = Path(temp)
        ce_summary = check_resume(train, val, path)
        kd_config = RunConfig("S_A", "kd", 42, 2, 4, teacher_key="T_A")
        loader = make_train_loader(train, batch_size=4)
        before = start_student(42, "cpu").conv1.weight.detach().clone()
        kd_model, kd_summary = train_run(kd_config, loader, val, teacher=teacher,
                                         device="cpu", checkpoint_dir=path / "kd")
        assert not torch.equal(before, kd_model.conv1.weight)
        assert all(p.grad is None for p in teacher.parameters())
        records = []
        for group, summary in (("S0", ce_summary), ("S_A", kd_summary)):
            for row in summary["history"]:
                assert abs(row["val_score"] - (
                    row["val_acc"] + row["mean_single_val_acc"]
                ) / 2) < 1e-12
            csv_path, rows = export_predictions(summary["best_path"], val["jpeg_l2"], group,
                                                42, "jpeg_l2", "synthetic", "cpu",
                                                path / f"{group}.csv")
            assert rows == len(val_set)
            with csv_path.open(newline="", encoding="utf-8") as handle:
                records.append(list(csv.DictReader(handle)))
        for left, right in zip(*records, strict=True):
            assert all(left[key] == right[key] for key in
                       ("dataset", "image_id", "condition", "seed", "label"))
            for row in (left, right):
                scores = np.array([float(row[f"logit_{i}"]) for i in range(10)])
                assert np.isfinite(scores).all() and scores.argmax() == int(row["prediction"])
    print("Offline synthetic smoke PASSED")


if __name__ == "__main__":
    main()
