"""CIFAR-10 development split and shared views for all student groups."""

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision.datasets import CIFAR10

from dda_config import (BATCH_SIZE, CIFAR_ROOT, DEV_TRAIN_IMAGES, DEV_VAL_IMAGES,
                        PAIR_SEED, SPLIT_SEED, TRAIN_SIZE, VALIDATION_VIEW_SEED, VAL_SIZE)
from dda_corruptions import SINGLE_CONDITIONS, VALIDATION_CONDITIONS, render_view

TRAIN_CONDITIONS = tuple(SINGLE_CONDITIONS)


class IndexedDataset(Dataset):
    def __init__(self, images, labels, image_ids, training_seed=None):
        self.images = images
        self.labels = labels
        self.image_ids = image_ids
        self.training_seed = training_seed
        self.epoch = 0

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        image_id = int(self.image_ids[idx])
        if self.training_seed is not None:
            image = training_view(image, self.training_seed, self.epoch, image_id)
        return image, int(self.labels[idx]), image_id


def training_view(image, seed, epoch, image_id):
    rng = np.random.default_rng([seed, epoch, image_id])
    top, left = rng.integers(0, 9, size=2)
    padded = np.pad(image, ((4, 4), (4, 4), (0, 0)), mode="reflect")
    view = padded[top:top + 32, left:left + 32]
    if rng.random() < 0.5:
        view = view[:, ::-1]
    if rng.random() < 0.5:
        condition = TRAIN_CONDITIONS[rng.integers(len(TRAIN_CONDITIONS))]
        view = render_view(view, condition, seed=seed, image_id=image_id,
                           sample_key=(epoch,))
    return view


def collate_views(samples):
    images, labels, ids = zip(*samples)
    # Keep bank and batches compact until conversion on the destination device.
    pixels = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous()
    return pixels, torch.tensor(labels), torch.tensor(ids)


def device_images(images, device):
    # Also accept existing [0, 1] float batches from integration callers.
    if images.dtype == torch.uint8:
        return images.to(device, dtype=torch.float32, non_blocking=True).div_(255)
    return images.to(device, non_blocking=True)


class EpochSampler(Sampler):
    def __init__(self, dataset, seed):
        self.dataset = dataset
        self.seed = seed

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.dataset.epoch, 1])
        return iter(rng.permutation(len(self.dataset)).tolist())


def _stratified_split(labels, seed):
    # Preserve the original split and sample IDs.
    rng = np.random.RandomState(seed)
    train, val = [], []
    for cls in range(10):
        ids = np.flatnonzero(labels == cls)
        if len(ids) != 5000:
            raise ValueError(f"CIFAR-10 training class {cls} has {len(ids)} images")
        rng.shuffle(ids)
        train.extend(ids[:4500])
        val.extend(ids[4500:])
    train_ids = np.sort(np.asarray(train, dtype=np.int64))
    val_ids = np.sort(np.asarray(val, dtype=np.int64))
    if len(train_ids) != TRAIN_SIZE or len(val_ids) != VAL_SIZE:
        raise ValueError("unexpected CIFAR-10 split size")
    return train_ids, val_ids


def build_datasets(seed=PAIR_SEED, dev=False, download=False):
    base = CIFAR10(root=str(CIFAR_ROOT), train=True, download=download)
    labels = np.asarray(base.targets, dtype=np.int64)
    train_ids, val_ids = _stratified_split(labels, SPLIT_SEED)
    if dev:
        rng = np.random.RandomState(SPLIT_SEED)
        train_ids = np.sort(rng.permutation(train_ids)[:DEV_TRAIN_IMAGES])
        val_ids = np.sort(rng.permutation(val_ids)[:DEV_VAL_IMAGES])
    return (
        IndexedDataset(base.data[train_ids], labels[train_ids], train_ids,
                       training_seed=seed),
        IndexedDataset(base.data[val_ids], labels[val_ids], val_ids),
    )


def make_train_loader(dataset, batch_size=BATCH_SIZE, num_workers=0, pin_memory=False):
    return DataLoader(
        dataset, batch_size=batch_size, sampler=EpochSampler(dataset, dataset.training_seed),
        num_workers=num_workers, pin_memory=pin_memory, collate_fn=collate_views,
        generator=torch.Generator().manual_seed(dataset.training_seed),
    )


def make_view_loaders(dataset, *, conditions=VALIDATION_CONDITIONS,
                      batch_size=BATCH_SIZE, pin_memory=False, seed=VALIDATION_VIEW_SEED):
    """Render fixed uint8 views once. Validation uses the default 13 conditions."""
    loaders = {}
    for condition in conditions:
        views = dataset.images
        if condition != "clean":
            views = np.empty_like(dataset.images)
            for i, (image, image_id) in enumerate(zip(dataset.images, dataset.image_ids)):
                views[i] = render_view(image, condition, seed=seed, image_id=int(image_id))
        view_set = IndexedDataset(views, dataset.labels, dataset.image_ids)
        loaders[condition] = DataLoader(view_set, batch_size=batch_size,
                                        collate_fn=collate_views, pin_memory=pin_memory)
    return loaders


def build_loaders(seed=PAIR_SEED, dev=False, batch_size=BATCH_SIZE,
                  num_workers=0, *, pin_memory=False, download=False):
    train_set, val_set = build_datasets(seed=seed, dev=dev, download=download)
    return (make_train_loader(train_set, batch_size, num_workers, pin_memory),
            make_view_loaders(val_set, batch_size=batch_size, pin_memory=pin_memory))


def split_manifest(seed=SPLIT_SEED, *, download=False):
    base = CIFAR10(root=str(CIFAR_ROOT), train=True, download=download)
    return _stratified_split(np.asarray(base.targets), seed)
