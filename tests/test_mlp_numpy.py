import numpy as np

from src.mlp_numpy import MLP
from src.perceptron import Perceptron
from src.toy_data import XOR, make_moons_2d


def test_perceptron_fails_xor():
    X, y = XOR
    errors = Perceptron(lr=0.1, activation="step", epochs=100).fit(X, y)
    assert min(errors) > 0


def test_mlp_learns_xor():
    X, y = XOR
    mlp = MLP([2, 4, 1], lr=0.5)
    mlp.fit(X, y, epochs=10000)
    assert mlp.predict(X).tolist() == [0, 1, 1, 0]


def test_gradient_check():
    X, y = XOR
    mlp = MLP([2, 3, 1])
    mlp.forward(X)
    dW, _ = mlp.backward(y)
    eps = 1e-5
    for l, W in enumerate(mlp.W):
        for idx in np.ndindex(W.shape):
            original = W[idx]
            W[idx] = original + eps
            plus = mlp.loss(mlp.forward(X), y)
            W[idx] = original - eps
            minus = mlp.loss(mlp.forward(X), y)
            W[idx] = original
            numeric = (plus - minus) / (2 * eps)
            assert abs(numeric - dW[l][idx]) < 1e-6, (l, idx)


def test_bias_gradient_check():
    X, y = XOR
    mlp = MLP([2, 3, 1])
    mlp.forward(X)
    _, db = mlp.backward(y)
    eps = 1e-5
    for l, b in enumerate(mlp.b):
        for idx in np.ndindex(b.shape):
            original = b[idx]
            b[idx] = original + eps
            plus = mlp.loss(mlp.forward(X), y)
            b[idx] = original - eps
            minus = mlp.loss(mlp.forward(X), y)
            b[idx] = original
            assert abs((plus - minus) / (2 * eps) - db[l][idx]) < 1e-6, (l, idx)


def test_loss_decreases():
    X, y = make_moons_2d()
    losses = MLP([2, 8, 1], lr=0.5).fit(X, y, epochs=2000)
    assert losses[-1] < losses[0]


def test_lr_schedule_is_applied():
    X, y = XOR
    mlp = MLP([2, 2, 1], lr=0.5)
    mlp.fit(X, y, epochs=3, lr_schedule=lambda epoch, loss: 0.1 * (epoch + 1))
    assert np.isclose(mlp.lr, 0.3)
