"""From-scratch multilayer perceptron for Stage 2B (NumPy only).

Sigmoid on every layer, binary cross-entropy loss, full-batch gradient descent
with optional momentum and an optional learning-rate schedule.
"""

import numpy as np


def _sigmoid(z):
    # same clipping as src/perceptron.py so np.exp never overflows
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


class MLP:
    def __init__(self, layer_sizes, lr=0.5, momentum=0.0, seed=42):
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes needs at least an input and an output size")
        self.layer_sizes = list(layer_sizes)
        self.lr = lr
        self.momentum = momentum
        rng = np.random.default_rng(seed)
        # W[l] has shape (n_in, n_out); scaled init keeps early pre-activations near sigmoid's linear range
        self.W = [rng.normal(0, 1 / np.sqrt(n_in), (n_in, n_out))
                  for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:])]
        self.b = [np.zeros((1, n_out)) for n_out in layer_sizes[1:]]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.cache = []

    def forward(self, X):
        """Return the output probabilities, shape (n, n_out). Caches every layer's activation."""
        a = np.asarray(X, dtype=float)
        self.cache = [a]
        for W, b in zip(self.W, self.b):
            a = _sigmoid(a @ W + b)
            self.cache.append(a)
        return a

    @staticmethod
    def _as_column(y, like):
        return np.asarray(y, dtype=float).reshape(like.shape)

    def loss(self, y_hat, y):
        """Mean binary cross-entropy."""
        y_hat = np.clip(y_hat, 1e-12, 1 - 1e-12)
        y = self._as_column(y, y_hat)
        return float(-np.mean(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat)))

    def backward(self, y):
        """Gradients of the mean BCE w.r.t. W and b, using the activations cached by forward()."""
        if not self.cache:
            raise RuntimeError("call forward() before backward()")
        y_hat = self.cache[-1]
        y = self._as_column(y, y_hat)
        n = y_hat.shape[0]
        dW = [None] * len(self.W)
        db = [None] * len(self.b)
        # sigmoid output + BCE: dL/dz_out simplifies to (y_hat - y) / n
        delta = (y_hat - y) / n
        for l in range(len(self.W) - 1, -1, -1):
            a_prev = self.cache[l]
            dW[l] = a_prev.T @ delta
            db[l] = delta.sum(axis=0, keepdims=True)
            if l > 0:
                delta = (delta @ self.W[l].T) * a_prev * (1 - a_prev)
        return dW, db

    def update(self, dW, db):
        """Gradient step with momentum: v = momentum * v - lr * grad; param += v."""
        for l in range(len(self.W)):
            self.vW[l] = self.momentum * self.vW[l] - self.lr * dW[l]
            self.vb[l] = self.momentum * self.vb[l] - self.lr * db[l]
            self.W[l] += self.vW[l]
            self.b[l] += self.vb[l]

    def fit(self, X, y, epochs, lr_schedule=None):
        """Full-batch training. Returns the loss at each epoch (measured before that epoch's update)."""
        losses = []
        for epoch in range(epochs):
            y_hat = self.forward(X)
            current = self.loss(y_hat, y)
            if lr_schedule is not None:
                self.lr = lr_schedule(epoch, current)
            dW, db = self.backward(y)
            self.update(dW, db)
            losses.append(current)
        return losses

    def predict(self, X):
        out = self.forward(X)
        preds = (out >= 0.5).astype(int)
        return preds.ravel() if preds.shape[1] == 1 else preds

    def hidden_activations(self, X, layer=0):
        """Activations of hidden layer `layer` (0 = first hidden layer), for visualising the learned remapping."""
        self.forward(X)
        return self.cache[layer + 1]
