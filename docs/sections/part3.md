# Stage 2B: XOR and a From-Scratch Multilayer Perceptron

All code is NumPy only: `src/mlp_numpy.py` (`MLP`), reusing `XOR`, `make_moons_2d`, `Perceptron` and `plot_decision_boundary` from Stage 2A. Every run uses seed 42.

## Why a single perceptron cannot learn XOR

XOR outputs 1 for `(0, 1)` and `(1, 0)` and 0 for `(0, 0)` and `(1, 1)`. The two classes sit on opposite diagonals of the unit square, so no straight line separates them. A perceptron's decision boundary `w · x + b = 0` is always a straight line, so it can get at most 3 of the 4 points right.

The step perceptron (lr 0.1, 100 epochs) never reaches zero errors. Errors per epoch go `3, 3, 4, 4, 4, ...` and settle into a cycle at 4 errors: each update fixes one point and breaks another, so the weights oscillate around `w = (-0.1, 0), b = 0` and never converge. The best epoch still misclassifies 3 points. A sigmoid perceptron (delta rule, 1000 epochs) does no better: its outputs collapse to about 0.5 for every input (`0.503, 0.500, 0.497, 0.494`), the least-wrong answer a single line can give. The notebook plots the four XOR points with the perceptron's final line to show this.

## The MLP

`MLP(layer_sizes, lr, momentum, seed)` stacks fully connected layers with a sigmoid on every layer and minimises mean binary cross-entropy.

- **Initialisation:** `W[l] ~ N(0, 1/sqrt(n_in))`, biases zero. The scaling keeps the first pre-activations inside sigmoid's steep region, so gradients do not vanish at the start.
- **Forward pass:** `a[l+1] = sigmoid(a[l] @ W[l] + b[l])`, with every activation cached for the backward pass.
- **Backward pass:** for sigmoid output with BCE the output error simplifies to `delta = (y_hat - y) / n`. Each layer then gets `dW[l] = a[l].T @ delta`, `db[l] = sum(delta)`, and the error moves back with `delta = (delta @ W[l].T) * a[l] * (1 - a[l])`.
- **Update:** `v = momentum * v - lr * grad; param += v`. Momentum 0 gives plain gradient descent. Task 4 uses the momentum and `lr_schedule` hooks.

**Correctness check.** `tests/test_mlp_numpy.py` compares every analytic weight and bias gradient of `MLP([2, 3, 1])` on XOR with a central-difference numerical gradient (eps `1e-5`). Every entry agrees within `1e-6`, so the backpropagation is correct.

## The MLP learns XOR

`MLP([2, 4, 1], lr=0.5)`, full batch, 10,000 epochs:

| Epoch | 1 | 100 | 500 | 1000 | 2000 | 5000 | 10000 |
|---|---|---|---|---|---|---|---|
| BCE loss | 0.705 | 0.685 | 0.463 | 0.086 | 0.017 | 0.004 | 0.002 |

The loss first drops below 0.5 at epoch 443, below 0.1 at epoch 955 and below 0.01 at epoch 2747. The final outputs are `0.001, 0.998, 0.998, 0.003`, so all four points are classified correctly. The loss curve has a long flat start (the first ~300 epochs): all hidden units begin near the same small weights and must break symmetry before the network finds the XOR solution. After that the loss falls steeply.

Two hidden units are enough. `MLP([2, 2, 1])` also solves XOR (final loss 0.004), and it did so for each of seeds 0 to 4.

## How the hidden layer remaps XOR

Activations of the two hidden units of `MLP([2, 2, 1])` after training:

| Input | y | h1 | h2 |
|---|---|---|---|
| (0, 0) | 0 | 0.98 | 0.98 |
| (0, 1) | 1 | 0.02 | 1.00 |
| (1, 0) | 1 | 1.00 | 0.02 |
| (1, 1) | 0 | 0.98 | 0.99 |

In hidden space both class-0 inputs land on the same corner, about `(1, 1)`, while the class-1 inputs move to `(0, 1)` and `(1, 0)`. Each hidden unit acts like a NAND-style detector for one of the "only one input is on" cases. The output unit then only needs to tell "both hidden units high" from "one hidden unit low", which a single line does: roughly an AND of `h1` and `h2`, negated. **The hidden layer turned a problem that is not linearly separable into one that is.** The notebook plots the four points in hidden space to show this.

## Perceptron vs MLP on a nonlinear dataset

On `make_moons_2d` (200 points, noise 0.1), lr 0.5 for the MLPs:

| Model | Final loss | Training accuracy |
|---|---|---|
| Step perceptron, lr 0.1, 100 epochs | (no BCE; 32 errors at best) | 83.5% |
| MLP [2, 8, 1], 5000 epochs | 0.037 | 99.5% |
| MLP [2, 16, 1], 5000 epochs | 0.042 | 99.0% |
| MLP [2, 16, 16, 1], 5000 epochs | 0.005 | 100% |

The perceptron's straight line cuts through both moons and stalls at 83.5%. Every MLP bends its boundary around the moons. The notebook shows the decision boundaries side by side, along with the perceptron's error curve next to the MLP loss curves.

**Observations**

- A hidden layer with a nonlinear activation is what lets the network represent curved decision boundaries. Without the nonlinearity, stacked linear layers collapse into one linear map and would fail XOR just like the perceptron.
- A deeper network fits the training data more tightly (loss 0.005). On a noisy dataset that is a sign of possible overfitting, not just a better model. Stage 3 handles this with a validation split, dropout and early stopping.
- Full-batch gradient descent with sigmoids is slow: the flat start on XOR shows the cost of small sigmoid gradients. That motivates the momentum and adaptive learning rates in Task 4, and ReLU with Adam in Stage 3.
