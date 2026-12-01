"""Stage 2C: manual backprop check and optimization strategies (NumPy only)."""
import copy

import numpy as np

from src.mlp_numpy import MLP


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def manual_output_weight_update(mlp, x, y, j):
    """One gradient-descent step for the weight from last-hidden unit j to the single output.

    Uses explicit scalar chain-rule arithmetic on a single sample (no call to mlp.backward).
    The model is not modified; w_new is what plain SGD with lr = mlp.lr would give.

    Chain rule for sigmoid output + binary cross-entropy:
        dL/dw_j = dL/dy_hat * dy_hat/dz_out * dz_out/dw_j
                = (y_hat - y) / (y_hat (1 - y_hat)) * y_hat (1 - y_hat) * a_j
                = (y_hat - y) * a_j = delta * a_j
    """
    if mlp.W[-1].shape[1] != 1:
        raise ValueError("manual_output_weight_update needs a network with a single output unit")

    # forward pass through the hidden layers to get the last hidden activations
    a = np.asarray(x, dtype=float).reshape(1, -1)
    for W, b in zip(mlp.W[:-1], mlp.b[:-1]):
        a = _sigmoid(a @ W + b)
    hidden = a.ravel()

    # output unit, written out as scalars
    w_out = mlp.W[-1][:, 0]
    b_out = float(mlp.b[-1][0, 0])
    z_out = b_out
    for k in range(hidden.size):
        z_out += float(hidden[k]) * float(w_out[k])
    y_hat = 1.0 / (1.0 + np.exp(-z_out))

    delta = y_hat - float(y)          # dL/dz_out
    a_j = float(hidden[j])            # dz_out/dw_j
    grad = delta * a_j                # dL/dw_j
    w_old = float(w_out[j])
    w_new = w_old - mlp.lr * grad

    return {
        "z_out": float(z_out),
        "y_hat": float(y_hat),
        "delta": float(delta),
        "a_j": a_j,
        "grad": float(grad),
        "w_old": w_old,
        "w_new": float(w_new),
    }


def step_decay(lr0, drop=0.5, every=1000):
    """Learning rate lr0 * drop ** (epoch // every), with 0-based epochs."""
    if every <= 0:
        raise ValueError("every must be positive")

    def schedule(epoch, loss=None):
        return lr0 * drop ** (epoch // every)

    return schedule


class BoldDriver:
    """Adaptive learning rate: grow by `up` when the loss fell, shrink by `down` when it rose.

    Stateful (remembers the previous loss), so use a fresh instance per training run.
    max_lr (optional) caps the growth; without it the lr grows by `up` every epoch
    the loss keeps falling, which is unbounded.
    """

    def __init__(self, lr0, up=1.05, down=0.5, max_lr=None):
        self.lr0 = lr0
        self.up = up
        self.down = down
        self.max_lr = max_lr
        self.lr = lr0
        self.prev_loss = None

    def __call__(self, epoch, loss):
        if loss is None or not np.isfinite(loss):
            return self.lr
        if self.prev_loss is not None:
            if loss < self.prev_loss:
                self.lr *= self.up
                if self.max_lr is not None:
                    self.lr = min(self.lr, self.max_lr)
            elif loss > self.prev_loss:
                self.lr *= self.down
        self.prev_loss = loss
        return self.lr


def compare_runs(configs, X, y, layer_sizes, epochs, seed=42, return_models=False):
    """Train one MLP per config from the same seed and return the loss curve of each.

    Each config holds MLP keyword arguments (lr, momentum, ...) plus an optional
    "lr_schedule". Schedules are copied per run so a stateful one (BoldDriver)
    never leaks state between runs. With return_models=True, returns
    (curves, models) so callers can inspect the trained networks without retraining.
    """
    curves, models = {}, {}
    for name, cfg in configs.items():
        kwargs = dict(cfg)
        schedule = kwargs.pop("lr_schedule", None)
        if "seed" in kwargs:
            # every run must start from the same weights, so the seed is set once for all of them
            raise ValueError(f"config {name!r} sets 'seed'; pass seed to compare_runs instead")
        if schedule is not None:
            schedule = copy.deepcopy(schedule)
        mlp = MLP(list(layer_sizes), seed=seed, **kwargs)
        curves[name] = list(mlp.fit(X, y, epochs, lr_schedule=schedule))
        models[name] = mlp
    return (curves, models) if return_models else curves


def epochs_to_reach(losses, target):
    """First epoch (1-based) whose loss is <= target, or None if it never gets there."""
    for i, value in enumerate(losses, start=1):
        if value <= target:
            return i
    return None
