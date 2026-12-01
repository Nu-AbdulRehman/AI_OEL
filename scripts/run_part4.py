"""Regenerate the numbers and figures used in docs/sections/part4.md.

Run from the repo root:  python scripts/run_part4.py [--fig-dir DIR]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.mlp_numpy import MLP  # noqa: E402
from src.optim_numpy import BoldDriver, compare_runs, epochs_to_reach, manual_output_weight_update, step_decay  # noqa: E402
from src.toy_data import make_moons_2d  # noqa: E402

LAYERS = [2, 8, 1]
EPOCHS = 5000
TARGET = 0.1


def hand_calculation():
    mlp = MLP([2, 2, 1], lr=0.5)
    x, y, j = np.array([1.0, 0.0]), 1.0, 0
    out = manual_output_weight_update(mlp, x, y, j)
    z_h = x @ mlp.W[0] + mlp.b[0].ravel()
    a_h = 1 / (1 + np.exp(-z_h))
    mlp.forward(x.reshape(1, -1))
    dW, _ = mlp.backward(np.array([[y]]))

    print("## Hand calculation: MLP([2, 2, 1]), lr 0.5, x = [1, 0], y = 1, weight hidden 0 -> output\n")
    print(f"W1 = {np.round(mlp.W[0], 6).tolist()}, b1 = {mlp.b[0].ravel().tolist()}")
    print(f"W2 = {np.round(mlp.W[1].ravel(), 6).tolist()}, b2 = {mlp.b[1].ravel().tolist()}\n")
    rows = [
        ("z_h0", "x1*W1[0,0] + x2*W1[1,0] + b1[0]", z_h[0]),
        ("a_h0 = a_j", "sigmoid(z_h0)", a_h[0]),
        ("z_h1", "x1*W1[0,1] + x2*W1[1,1] + b1[1]", z_h[1]),
        ("a_h1", "sigmoid(z_h1)", a_h[1]),
        ("z_out", "a_h0*W2[0] + a_h1*W2[1] + b2", out["z_out"]),
        ("y_hat", "sigmoid(z_out)", out["y_hat"]),
        ("delta", "y_hat - y", out["delta"]),
        ("grad", "delta * a_j", out["grad"]),
        ("w_old", "W2[0]", out["w_old"]),
        ("w_new", "w_old - lr * grad", out["w_new"]),
    ]
    print("| Quantity | Formula | Value |\n|---|---|---|")
    for name, formula, value in rows:
        print(f"| {name} | `{formula}` | {value:.6f} |")
    print(f"\nmlp.backward dW[1][0,0] = {dW[1][0, 0]:.12f}, manual grad = {out['grad']:.12f}, "
          f"abs diff = {abs(dW[1][0, 0] - out['grad']):.2e}\n")


def summarize(title, curves, X, y, configs):
    print(f"## {title}\n")
    print("| Run | Loss after epoch 1 | Final loss | Epochs to loss <= 0.1 | Train accuracy |\n|---|---|---|---|---|")
    for name, losses in curves.items():
        kwargs = dict(configs[name])
        schedule = kwargs.pop("lr_schedule", None)
        mlp = MLP(LAYERS, seed=42, **kwargs)
        import copy
        mlp.fit(X, y, EPOCHS, lr_schedule=copy.deepcopy(schedule))
        acc = (mlp.predict(X) == y).mean()
        reach = epochs_to_reach(losses, TARGET)
        print(f"| {name} | {losses[0]:.4f} | {losses[-1]:.4f} | {reach if reach else 'not reached'} | {acc:.3f} |")
    print()


def plot(curves, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, losses in curves.items():
        ax.plot(losses, label=name)
    ax.axhline(TARGET, color="grey", ls="--", lw=0.8)
    ax.set(xlabel="epoch", ylabel="BCE loss", title=title, yscale="log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fig-dir", default=None)
    args = parser.parse_args()

    hand_calculation()
    X, y = make_moons_2d()

    mom_cfg = {"momentum 0.0": {"lr": 0.1, "momentum": 0.0}, "momentum 0.9": {"lr": 0.1, "momentum": 0.9}}
    mom = compare_runs(mom_cfg, X, y, LAYERS, EPOCHS)
    summarize(f"Momentum on moons (MLP {LAYERS}, lr 0.1, {EPOCHS} epochs)", mom, X, y, mom_cfg)

    lr_cfg = {
        "fixed lr 0.5": {"lr": 0.5},
        "step_decay(0.5, 0.5, 1000)": {"lr": 0.5, "lr_schedule": step_decay(0.5, 0.5, 1000)},
        "BoldDriver(0.5)": {"lr": 0.5, "lr_schedule": BoldDriver(0.5)},
    }
    lrs = compare_runs(lr_cfg, X, y, LAYERS, EPOCHS)
    summarize(f"Learning-rate schedules on moons (MLP {LAYERS}, {EPOCHS} epochs)", lrs, X, y, lr_cfg)

    bd = BoldDriver(0.5)
    MLP(LAYERS, lr=0.5, seed=42).fit(X, y, EPOCHS, lr_schedule=bd)
    print(f"BoldDriver final lr after {EPOCHS} epochs: {bd.lr:.4f}")

    if args.fig_dir:
        os.makedirs(args.fig_dir, exist_ok=True)
        plot(mom, "Momentum (lr 0.1)", os.path.join(args.fig_dir, "part4_momentum.png"))
        plot(lrs, "Learning-rate schedules", os.path.join(args.fig_dir, "part4_lr_schedules.png"))


if __name__ == "__main__":
    main()
