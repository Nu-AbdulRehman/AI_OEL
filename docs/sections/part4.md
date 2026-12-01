# Part 4: Stage 2C, manual backpropagation check and optimization strategies

> **Provisional numbers.** These values were produced by `scripts/run_part4.py` against a stand-in `MLP` and toy data written to the PLAN.md Task 2/3 interfaces, because `src/mlp_numpy.py` (#4) and `src/toy_data.py` (#3) are not on `main` yet. Re-run `python scripts/run_part4.py` after they merge and replace the tables; the conclusions below should still hold, but exact values depend on their weight initialisation and data generator.

Code: `src/optim_numpy.py`, tests: `tests/test_optim_numpy.py`.

## 1. One backpropagation step by hand

Network `MLP([2, 2, 1])` (sigmoid everywhere, binary cross-entropy), learning rate 0.5, seed 42. One training sample `x = [1, 0]`, target `y = 1`. We update the weight `W2[0]` that connects hidden unit 0 to the output.

Initial weights: `W1 = [[0.215468, -0.735380], [0.530649, 0.665080]]`, `b1 = [0, 0]`, `W2 = [-1.379590, -0.920780]`, `b2 = 0`.

For a sigmoid output with binary cross-entropy, the chain rule collapses neatly:

`dL/dw_j = dL/dy_hat * dy_hat/dz_out * dz_out/dw_j = (y_hat - y) / (y_hat(1 - y_hat)) * y_hat(1 - y_hat) * a_j = (y_hat - y) * a_j`

| Quantity | Formula | Value |
|---|---|---|
| z_h0 | `x1*W1[0,0] + x2*W1[1,0] + b1[0]` | 0.215468 |
| a_h0 = a_j | `sigmoid(z_h0)` | 0.553659 |
| z_h1 | `x1*W1[0,1] + x2*W1[1,1] + b1[1]` | -0.735380 |
| a_h1 | `sigmoid(z_h1)` | 0.324015 |
| z_out | `a_h0*W2[0] + a_h1*W2[1] + b2` | -1.062170 |
| y_hat | `sigmoid(z_out)` | 0.256895 |
| delta | `y_hat - y` | -0.743105 |
| grad | `delta * a_j` | -0.411427 |
| w_old | `W2[0]` | -1.379590 |
| w_new | `w_old - lr * grad` | -1.173877 |

**Check against NumPy:** `mlp.backward` gives `dW[1][0, 0] = -0.411427097136`, identical to the hand value (absolute difference 0, test tolerance 1e-10).

**Reading it:** the network predicts 0.257 for a positive sample, so `delta` is negative. Hidden unit 0 is active (0.554), so the gradient on its outgoing weight is negative and gradient descent *increases* the weight (-1.380 → -1.174). That pushes `z_out` up and the next prediction closer to 1. The size of the step scales with how wrong the output is (`delta`) and how active the hidden unit is (`a_j`): a hidden unit that is off barely changes its outgoing weight.

## 2. Momentum

Same seed (identical starting weights, first-epoch loss 0.6732 for both), `MLP([2, 8, 1])` on `make_moons_2d` (200 points), lr 0.1, 5000 full-batch epochs.

| Run | Loss after epoch 1 | Final loss | Epochs to loss <= 0.1 | Train accuracy |
|---|---|---|---|---|
| momentum 0.0 | 0.6732 | 0.2693 | not reached | 0.885 |
| momentum 0.9 | 0.6732 | 0.0102 | 1757 | 1.000 |

Figure: `scripts/run_part4.py --fig-dir <dir>` writes `part4_momentum.png` (log-scale loss vs epoch).

**Observations:** without momentum the loss drops quickly to about 0.27 and then sits on a plateau for the remaining ~4000 epochs. At that point the network has found a roughly linear boundary (88.5% accuracy) and the gradient pointing towards the curved boundary is tiny. With momentum 0.9 the velocity accumulates those small, consistent gradient components (an effective step about 1/(1 - 0.9) = 10x larger along a steady direction). The run still pauses on the same plateau (around epochs 100 to 1200) but escapes it, reaches loss 0.1 at epoch 1757 and classifies every training point correctly. Momentum helps most exactly where plain gradient descent is slow: flat regions and long shallow valleys.

## 3. Learning-rate schedules

Same network and data, initial lr 0.5, 5000 epochs, no momentum.

| Run | Loss after epoch 1 | Final loss | Epochs to loss <= 0.1 | Train accuracy |
|---|---|---|---|---|
| fixed lr 0.5 | 0.6732 | 0.0373 | 3020 | 0.995 |
| step_decay(0.5, drop 0.5, every 1000) | 0.6732 | 0.2349 | not reached | 0.905 |
| BoldDriver(0.5, up 1.05, down 0.5) | 0.6732 | ~0 (1e-12, the loss clip) | 296 | 1.000 |

Figure: `part4_lr_schedules.png`.

**Observations:**

- **Fixed lr 0.5** escapes the plateau around epoch 1700 and gets to loss 0.1 at epoch 3020.
- **Step decay** halves the learning rate every 1000 epochs (0.5 → 0.25 → 0.125 → ...). Here that is harmful: the learning rate shrinks while the network is still on the plateau, so it never builds up enough progress to leave it. By epoch 4000 the lr is 0.03. Decay schedules are meant to fine-tune *after* the model is near a minimum. Decaying too early (or too aggressively) freezes training.
- **Bold Driver** is fastest by far (loss 0.1 at epoch 296, 10x faster than fixed). The loss falls almost every epoch, so the learning rate grows by 5% per epoch and the plateau is crossed with ever-larger steps. Whenever an overshoot raises the loss, the rate is halved, which shows up as small wiggles in the curve.
- **Caveat on Bold Driver:** the rule has no upper bound. Because the loss kept falling, the final learning rate was about 1.5e12, and the loss reached the 1e-12 numerical clip. On this toy problem that just means the weights grew very large and the boundary became extremely sharp (overconfident, likely to overfit noisy data). In practice one adds a maximum learning rate, or reverts the step that increased the loss as in the original Bold Driver.

## 4. Takeaways

1. The hand-computed gradient equals the vectorised backward pass, so `MLP.backward` is trustworthy for the deeper experiments in Stage 3.
2. Plain gradient descent with a small constant lr can stall on plateaus. Momentum and adaptive learning rates are the two standard fixes, and both worked here.
3. A schedule has to match the shape of the loss curve: step decay helps late in training but hurt here because it started before the plateau was crossed.
4. Adaptive rules such as Bold Driver need a safety cap. Without one the learning rate grows without limit while the loss falls.
5. All runs share seed 42 (`compare_runs` builds each MLP with the same seed and copies any stateful schedule), so differences come from the optimizer alone and not from initialisation.
