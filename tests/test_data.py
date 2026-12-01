import pytest
import torch
from torch.utils.data import TensorDataset

import src.data as data
from src.data import (
    CLASSES,
    class_distribution,
    compute_channel_stats,
    make_loaders,
    split_train_val,
)


def fake_dataset(n, fill=None):
    # small stand-in for CIFAR-10 so most tests run without the download
    if fill is None:
        images = torch.rand(n, 3, 32, 32)
    else:
        images = torch.full((n, 3, 32, 32), float(fill))
    labels = torch.arange(n) % 10
    return TensorDataset(images, labels)


def test_split_sizes():
    train, val = split_train_val(fake_dataset(100), val_size=20)
    assert len(train) == 80
    assert len(val) == 20
    assert set(train.indices).isdisjoint(val.indices)


def test_split_is_deterministic():
    full = fake_dataset(100)
    first_train, first_val = split_train_val(full, val_size=20, seed=42)
    second_train, second_val = split_train_val(full, val_size=20, seed=42)
    assert first_train.indices == second_train.indices
    assert first_val.indices == second_val.indices


def test_channel_stats():
    images = torch.zeros(10, 3, 32, 32)
    for c in range(3):
        images[:, c] = c / 10
    mean, std = compute_channel_stats(TensorDataset(images, torch.zeros(10)))
    assert mean == pytest.approx([0.0, 0.1, 0.2], abs=1e-6)
    assert std == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)


def test_stats_use_train_only(monkeypatch):
    # train images are all 0 and test images are all 1, so any test leakage shows up in the mean
    monkeypatch.setattr(
        data, "load_cifar10",
        lambda root="data": (fake_dataset(100, fill=0.0), fake_dataset(20, fill=1.0)),
    )
    loaders = make_loaders(batch_size=16, val_size=20)
    assert loaders["mean"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)
    assert len(loaders["train"].dataset) == 80
    assert len(loaders["val"].dataset) == 20
    assert len(loaders["test"].dataset) == 20


def test_loaders_are_normalized(monkeypatch):
    monkeypatch.setattr(
        data, "load_cifar10",
        lambda root="data": (fake_dataset(200), fake_dataset(20)),
    )
    loaders = make_loaders(batch_size=200, val_size=20)
    images, labels = next(iter(loaders["train"]))
    assert images.shape == (180, 3, 32, 32)
    # after normalizing with train statistics, each channel should be close to mean 0 and std 1
    assert images.mean(dim=(0, 2, 3)) == pytest.approx([0.0, 0.0, 0.0], abs=1e-4)
    assert images.std(dim=(0, 2, 3)) == pytest.approx([1.0, 1.0, 1.0], abs=1e-2)


def test_class_distribution_fake():
    counts = class_distribution(fake_dataset(100))
    assert list(counts) == list(CLASSES)
    assert all(v == 10 for v in counts.values())


@pytest.mark.slow
def test_class_distribution_real():
    train, test = data.load_cifar10()
    assert len(train) == 50000
    assert len(test) == 10000
    assert all(v == 5000 for v in class_distribution(train).values())
