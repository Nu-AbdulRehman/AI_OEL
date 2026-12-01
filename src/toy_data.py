"""Small synthetic datasets for Stage 2 (NumPy only)."""

import numpy as np

_INPUTS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)

# logic gates: every one is (X of shape (4, 2), y of shape (4,))
AND = (_INPUTS, np.array([0, 0, 0, 1]))
OR = (_INPUTS, np.array([0, 1, 1, 1]))
XOR = (_INPUTS, np.array([0, 1, 1, 0]))


def make_blobs_2d(n=200, seed=42):
    """Two well separated Gaussian clusters: a linearly separable problem."""
    rng = np.random.default_rng(seed)
    half = n // 2
    class0 = rng.normal(loc=(-2.0, -2.0), scale=0.7, size=(half, 2))
    class1 = rng.normal(loc=(2.0, 2.0), scale=0.7, size=(n - half, 2))
    X = np.vstack([class0, class1])
    y = np.array([0] * half + [1] * (n - half))
    order = rng.permutation(n)
    return X[order], y[order]


def make_moons_2d(n=200, noise=0.1, seed=42):
    """Two interleaving half circles: no straight line separates them."""
    rng = np.random.default_rng(seed)
    half = n // 2
    t0 = np.linspace(0, np.pi, half)
    t1 = np.linspace(0, np.pi, n - half)
    upper = np.column_stack([np.cos(t0), np.sin(t0)])
    lower = np.column_stack([1 - np.cos(t1), 0.5 - np.sin(t1)])
    X = np.vstack([upper, lower]) + rng.normal(0, noise, size=(n, 2))
    y = np.array([0] * half + [1] * (n - half))
    order = rng.permutation(n)
    return X[order], y[order]
