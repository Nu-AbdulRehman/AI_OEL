import numpy as np
import pytest

from src.optim_numpy import BoldDriver, compare_runs, epochs_to_reach, manual_output_weight_update, step_decay


def _mlp_cls():
    return pytest.importorskip("src.mlp_numpy", reason="needs MLP from Task 3").MLP


def _xor():
    return pytest.importorskip("src.toy_data", reason="needs toy data from Task 2").XOR


def test_manual_update_matches_backward():
    MLP = _mlp_cls()
    mlp = MLP([2, 2, 1], lr=0.5)
    x = np.array([1.0, 0.0])
    out = manual_output_weight_update(mlp, x, 1, 0)

    mlp.forward(x.reshape(1, -1))
    dW, _ = mlp.backward(np.array([[1.0]]))
    assert out["grad"] == pytest.approx(dW[-1][0, 0], abs=1e-10)
    assert out["w_old"] == mlp.W[-1][0, 0]
    assert out["w_new"] == pytest.approx(out["w_old"] - 0.5 * out["grad"], abs=1e-15)


def test_manual_update_does_not_modify_model():
    MLP = _mlp_cls()
    mlp = MLP([2, 2, 1], lr=0.5)
    before = [w.copy() for w in mlp.W]
    manual_output_weight_update(mlp, np.array([1.0, 0.0]), 1, 0)
    for w0, w1 in zip(before, mlp.W):
        np.testing.assert_array_equal(w0, w1)


def test_step_decay():
    sched = step_decay(1.0, 0.5, 10)
    assert sched(0, None) == 1.0
    assert sched(9, None) == 1.0
    assert sched(10, None) == 0.5
    assert sched(20, None) == 0.25


def test_bold_driver():
    bd = BoldDriver(1.0)
    lrs = [bd(epoch, loss) for epoch, loss in enumerate([1.0, 0.8, 0.9])]
    assert lrs == pytest.approx([1.0, 1.05, 0.525])


def test_bold_driver_equal_loss_keeps_lr():
    bd = BoldDriver(0.2)
    assert [bd(0, 1.0), bd(1, 1.0)] == pytest.approx([0.2, 0.2])


def test_bold_driver_max_lr_caps_growth():
    bd = BoldDriver(1.0, max_lr=1.1)
    lrs = [bd(epoch, loss) for epoch, loss in enumerate([1.0, 0.9, 0.8, 0.7, 0.8])]
    assert lrs == pytest.approx([1.0, 1.05, 1.1, 1.1, 0.55])


def test_same_seed_same_init():
    _mlp_cls()
    X, y = _xor()
    curves = compare_runs(
        {"plain": {"lr": 0.5, "momentum": 0.0}, "momentum": {"lr": 0.5, "momentum": 0.9}},
        X, y, [2, 4, 1], epochs=5,
    )
    assert curves["plain"][0] == curves["momentum"][0]
    assert len(curves["plain"]) == 5


def test_compare_runs_copies_stateful_schedule():
    _mlp_cls()
    X, y = _xor()
    bd = BoldDriver(0.5)
    curves = compare_runs(
        {"a": {"lr": 0.5, "lr_schedule": bd}, "b": {"lr": 0.5, "lr_schedule": bd}},
        X, y, [2, 4, 1], epochs=50,
    )
    assert curves["a"] == curves["b"]
    assert bd.prev_loss is None


def test_compare_runs_return_models():
    _mlp_cls()
    X, y = _xor()
    curves, models = compare_runs({"a": {"lr": 0.5}}, X, y, [2, 4, 1], epochs=3, return_models=True)
    assert len(curves["a"]) == 3
    assert models["a"].predict(X).shape == (4,)


def test_epochs_to_reach():
    assert epochs_to_reach([0.5, 0.2, 0.09, 0.05], 0.1) == 3
    assert epochs_to_reach([0.5, 0.4], 0.1) is None
