import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

from src.data import CLASSES


@torch.no_grad()
def _predictions(model, loader):
    model.eval()
    preds, labels = [], []
    for x, y in loader:
        preds.append(model(x).argmax(1))
        labels.append(y)
    return torch.cat(preds).numpy(), torch.cat(labels).numpy()


def evaluate(model, test_loader):
    y_pred, y_true = _predictions(model, test_loader)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": p,
        "recall_macro": r,
        "f1_macro": f,
        "report": classification_report(y_true, y_pred, labels=range(len(CLASSES)), target_names=CLASSES, zero_division=0),
        "confusion": confusion_matrix(y_true, y_pred, labels=range(len(CLASSES))),
    }


def plot_history(history):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    for key in ("train_loss", "val_loss"):
        a.plot(history[key], label=key)
    for key in ("train_acc", "val_acc"):
        b.plot(history[key], label=key)
    a.set(xlabel="epoch", title="Loss"); b.set(xlabel="epoch", title="Accuracy")
    a.legend(); b.legend(); fig.tight_layout()
    return fig


def plot_confusion(cm, classes=CLASSES):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set(xlabel="predicted", ylabel="true", title="Confusion matrix (test)")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7)
    fig.colorbar(im); fig.tight_layout()
    return fig


@torch.no_grad()
def show_misclassified(model, test_ds, n=16, mean=None, std=None):
    model.eval()
    wrong = []
    for i in range(len(test_ds)):
        x, y = test_ds[i]
        p = int(model(x.unsqueeze(0)).argmax(1))
        if p != y:
            wrong.append((x, y, p))
            if len(wrong) == n:
                break
    fig, axes = plt.subplots(2, n // 2, figsize=(2 * n // 2, 4.5))
    for ax, (x, y, p) in zip(axes.flat, wrong):
        img = x.permute(1, 2, 0).numpy()
        if mean is not None:
            img = img * np.array(std) + np.array(mean)
        ax.imshow(np.clip(img, 0, 1)); ax.axis("off")
        ax.set_title(f"{CLASSES[y]}->{CLASSES[p]}", fontsize=8)
    fig.tight_layout()
    return fig
