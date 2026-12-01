import json
import os
import tempfile
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data import CLASSES, SEED, make_loaders
from src.model import CifarMLP


def run_epoch(model, loader, criterion, optimizer=None, device="cpu"):
    """One pass over loader. Trains when an optimizer is given, otherwise only evaluates.

    Returns (mean loss per sample, accuracy).
    """
    training = optimizer is not None
    model.train(training)
    total_loss, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += labels.size(0)
    return total_loss / seen, correct / seen


def train(
    model,
    loaders,
    max_epochs=60,
    patience=8,
    lr=1e-3,
    weight_decay=1e-4,
    ckpt_path="artifacts/best_model.pth",
    device="cpu",
    criterion=None,
    verbose=True,
):
    """Train with Adam, keep the checkpoint with the lowest validation loss, stop early.

    Training stops when validation loss has not improved for `patience` epochs,
    or after `max_epochs`. Only loaders["train"] and loaders["val"] are used.
    """
    model.to(device)
    criterion = criterion or nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    if os.path.dirname(ckpt_path):
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    for epoch in range(1, max_epochs + 1):
        start = time.time()
        train_loss, train_acc = run_epoch(model, loaders["train"], criterion, optimizer, device)
        val_loss, val_acc = run_epoch(model, loaders["val"], criterion, None, device)
        for key, value in zip(history, (train_loss, val_loss, train_acc, val_acc)):
            history[key].append(value)

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "config": model.config,
                    "mean": loaders.get("mean"),
                    "std": loaders.get("std"),
                    "classes": list(CLASSES),
                },
                ckpt_path,
            )
        else:
            epochs_without_improvement += 1

        if verbose:
            print(
                f"epoch {epoch:3d} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
                f"val loss {val_loss:.4f} acc {val_acc:.4f} | {time.time() - start:.1f}s"
                + (" *" if improved else "")
            )
        if epochs_without_improvement >= patience:
            if verbose:
                print(f"early stop: no val-loss improvement for {patience} epochs")
            break
    return history


def config_name(config):
    return "-".join(str(h) for h in config["hidden"])


def compare_architectures(configs, loaders, epochs=15, device="cpu", verbose=True):
    """Train each config for a fixed budget and return its best validation accuracy.

    Model selection uses the validation split only; the test loader is never touched.
    """
    results = {}
    train_val = {"train": loaders["train"], "val": loaders["val"]}
    with tempfile.TemporaryDirectory() as tmp:
        for config in configs:
            torch.manual_seed(SEED)
            model = CifarMLP(**config)
            if verbose:
                print(f"--- {config_name(config)} (dropout {model.dropout})")
            history = train(
                model, train_val, max_epochs=epochs, patience=epochs,
                ckpt_path=os.path.join(tmp, "ckpt.pth"), device=device, verbose=verbose,
            )
            results[config_name(config)] = max(history["val_acc"])
    return results


def in_memory(loader, shuffle, batch_size=None):
    """Materialize a loader's (already normalized) samples into one tensor dataset.

    Decoding 45k PIL images every epoch dominates CPU training time for an MLP,
    so the real run reads each split once and reuses the tensors.
    """
    images, labels = zip(*loader)
    ds = TensorDataset(torch.cat(images), torch.cat(labels))
    return DataLoader(ds, batch_size=batch_size or loader.batch_size, shuffle=shuffle)


def main(out_dir="artifacts", device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)
    raw = make_loaders(batch_size=128)
    loaders = {
        "train": in_memory(raw["train"], shuffle=True),
        "val": in_memory(raw["val"], shuffle=False),
        "mean": raw["mean"],
        "std": raw["std"],
    }

    configs = [
        {"hidden": (512,), "dropout": 0.3},
        {"hidden": (1024, 512), "dropout": 0.3},
        {"hidden": (1024, 512, 256), "dropout": 0.3},
    ]
    comparison = compare_architectures(configs, loaders, epochs=15, device=device)
    print("best val acc per architecture:", comparison)
    best = max(configs, key=lambda c: comparison[config_name(c)])

    torch.manual_seed(SEED)
    model = CifarMLP(**best)
    ckpt_path = os.path.join(out_dir, "best_model.pth")
    history = train(model, loaders, max_epochs=60, patience=8, ckpt_path=ckpt_path, device=device)

    ckpt = torch.load(ckpt_path, map_location="cpu")
    summary = {
        **history,
        "best_epoch": ckpt["epoch"],
        "stopped_epoch": len(history["val_loss"]),
        "best_val_loss": ckpt["val_loss"],
        "best_val_acc": ckpt["val_acc"],
        "config": ckpt["config"],
        "comparison": comparison,
        "hyperparameters": {
            "optimizer": "Adam", "lr": 1e-3, "weight_decay": 1e-4,
            "batch_size": 128, "max_epochs": 60, "patience": 8, "seed": SEED,
        },
    }
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"best epoch {ckpt['epoch']}, val acc {ckpt['val_acc']:.4f}, saved to {ckpt_path}")


if __name__ == "__main__":
    main()
