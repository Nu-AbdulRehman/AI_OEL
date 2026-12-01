import warnings

import numpy as np
import pytest

from src.perceptron import Perceptron, convergence_epoch, linear, sigmoid, step
from src.toy_data import AND, OR, XOR, make_blobs_2d, make_moons_2d


def test_learns_and():
    X, y = AND
    model = Perceptron(lr=0.1, epochs=20)
    model.fit(X, y)
    assert np.array_equal(model.predict(X), y)


def test_learns_or():
    X, y = OR
    model = Perceptron(lr=0.1, epochs=20)
    model.fit(X, y)
    assert np.array_equal(model.predict(X), y)


def test_convergence_epoch():
    assert convergence_epoch([3, 1, 0, 0]) == 3
    assert convergence_epoch([2, 1]) is None


def test_sigmoid_no_overflow():
    with warnings.catch_warnings():
        # turn any RuntimeWarning (such as overflow in exp) into a test failure
        warnings.simplefilter("error", RuntimeWarning)
        out = sigmoid(np.array([-1000.0, 1000.0]))
    assert np.all(np.isfinite(out))
    assert out == pytest.approx([0.0, 1.0], abs=1e-12)


def test_blobs_separable():
    X, y = make_blobs_2d()
    errors = Perceptron(lr=0.1, epochs=50).fit(X, y)
    assert errors[-1] == 0


def test_activations():
    z = np.array([-2.0, 0.0, 2.0])
    assert np.array_equal(step(z), [0, 1, 1])
    assert np.array_equal(linear(z), z)
    assert sigmoid(np.array([0.0]))[0] == pytest.approx(0.5)


def test_toy_data_shapes():
    for X, y in (AND, OR, XOR):
        assert X.shape == (4, 2)
        assert y.shape == (4,)
    for make in (make_blobs_2d, make_moons_2d):
        X, y = make(n=100)
        assert X.shape == (100, 2)
        assert y.shape == (100,)
        assert set(np.unique(y)) == {0, 1}


def test_sigmoid_and_linear_learn_and():
    X, y = AND
    for activation in ("sigmoid", "linear"):
        model = Perceptron(lr=0.1, activation=activation, epochs=500)
        model.fit(X, y)
        assert np.array_equal(model.predict(X), y), activation
