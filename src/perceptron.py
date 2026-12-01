"""Single-neuron perceptron and activation functions for Stage 2A (NumPy only)."""

import numpy as np


def step(z):
    return (np.asarray(z) >= 0).astype(int)


def sigmoid(z):
    # clipping keeps np.exp from overflowing for large |z|; sigmoid(+-500) is already 0 or 1 in float64
    z = np.clip(np.asarray(z, dtype=float), -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def linear(z):
    return np.asarray(z, dtype=float)


ACTIVATIONS = {"step": step, "sigmoid": sigmoid, "linear": linear}


class Perceptron:
    def __init__(self, lr=0.1, activation="step", epochs=20, seed=42):
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {list(ACTIVATIONS)}")
        self.lr = lr
        self.activation = activation
        self.epochs = epochs
        self.seed = seed
        self.w = None
        self.b = 0.0

    def _z(self, X):
        return np.asarray(X, dtype=float) @ self.w + self.b

    def output(self, X):
        """Raw activation output, before thresholding."""
        return ACTIVATIONS[self.activation](self._z(X))

    def predict(self, X):
        if self.activation == "step":
            return self.output(X)
        return (self.output(X) >= 0.5).astype(int)

    def fit(self, X, y):
        """Train one sample at a time; returns the number of misclassified samples in each epoch."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.seed)
        if self.activation == "step":
            self.w = np.zeros(X.shape[1])
            self.b = 0.0
        else:
            self.w = rng.normal(0, 0.01, X.shape[1])
            self.b = float(rng.normal(0, 0.01))

        errors = []
        for _ in range(self.epochs):
            mistakes = 0
            for xi, target in zip(X, y):
                z = xi @ self.w + self.b
                if self.activation == "step":
                    # classical perceptron rule: w += lr * (y - y_hat) * x
                    pred = int(z >= 0)
                    update = self.lr * (target - pred)
                else:
                    # delta rule: w += lr * (y - out) * f'(z) * x, with f'(z) = 1 for linear
                    out = ACTIVATIONS[self.activation](z)
                    grad = out * (1 - out) if self.activation == "sigmoid" else 1.0
                    pred = int(out >= 0.5)
                    update = self.lr * (target - out) * grad
                mistakes += int(pred != target)
                self.w += update * xi
                self.b += update
            errors.append(mistakes)
        return errors


def convergence_epoch(errors):
    """First epoch (1-based) with zero errors, or None if training never got there."""
    for epoch, count in enumerate(errors, start=1):
        if count == 0:
            return epoch
    return None


def plot_decision_boundary(predict_fn, X, y, ax, title):
    """Colour the plane by predicted class and draw the data points on top."""
    X = np.asarray(X, dtype=float)
    pad = 0.5
    xs = np.linspace(X[:, 0].min() - pad, X[:, 0].max() + pad, 200)
    ys = np.linspace(X[:, 1].min() - pad, X[:, 1].max() + pad, 200)
    xx, yy = np.meshgrid(xs, ys)
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    zz = np.asarray(predict_fn(grid)).reshape(xx.shape)
    ax.contourf(xx, yy, zz, levels=[-0.5, 0.5, 1.5], colors=["#9ecae1", "#fdae6b"], alpha=0.5)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolors="k", s=25)
    ax.set_title(title)
