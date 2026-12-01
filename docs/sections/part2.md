# Stage 2A: Perceptron, Learning Rate and Activation Functions

All code is NumPy only: `src/toy_data.py` (AND, OR, XOR, `make_blobs_2d`, `make_moons_2d`) and `src/perceptron.py` (`step`, `sigmoid`, `linear`, `Perceptron`, `convergence_epoch`, `plot_decision_boundary`). Every run uses seed 42.

## How the perceptron learns

A perceptron computes `z = w · x + b` and passes `z` through an activation function. It trains one sample at a time:

- **Step activation** uses the classical perceptron rule `w += lr * (y - y_hat) * x`. Weights only change when a sample is misclassified. Weights start at zero.
- **Sigmoid and linear activations** use the delta rule `w += lr * (y - out) * f'(z) * x`, where `f'(z) = out * (1 - out)` for sigmoid and `1` for linear. Every sample moves the weights a little, in proportion to how wrong the output is. Weights start from `N(0, 0.01)`. A sample is predicted as class 1 when the output is at least 0.5.

`fit` returns the number of misclassified samples in each epoch. `convergence_epoch` returns the first epoch (counting from 1) with zero errors.

## Learning-rate study on AND and OR

Step perceptron, 20 epochs, learning rates 0.001, 0.01, 0.1 and 1.0. The notebook plots errors per epoch for each rate.

| Gate | lr = 0.001 | lr = 0.01 | lr = 0.1 | lr = 1.0 |
|---|---|---|---|---|
| AND | epoch 6 | epoch 6 | epoch 4 | epoch 6 |
| OR | epoch 4 | epoch 4 | epoch 4 | epoch 4 |

Errors per epoch for AND were `2, 3, 3, 2, 1, 0, ...` and for OR `2, 2, 1, 0, ...`. Final weights scale with the learning rate: AND ends at `w = (0.002, 0.001), b = -0.003` with lr 0.001 and `w = (2, 1), b = -3` with lr 1.0.

**Observations**

- Both gates are linearly separable, so every learning rate converges, as the perceptron convergence theorem guarantees.
- With weights starting at zero and a step activation, the learning rate has **no real effect**. Every update is a multiple of `lr`, so the weights after any number of steps are the lr = 1 weights times `lr`. The sign of `z`, and so every prediction, is the same. Only the size of the weights changes, not the decision boundary.
- The one exception, AND with lr 0.1 converging at epoch 4 instead of 6, is a floating-point effect. 0.1 cannot be stored exactly, so a sum that should be exactly 0 comes out as a tiny nonzero number, and the `z >= 0` test flips for one sample. This is not a real speed-up.
- AND takes longer than OR because only one of its four inputs is positive. The boundary has to move further from where it starts, at `w = 0`.
- The learning rate does matter once the starting weights are not zero or the activation is not step. The delta-rule experiments below show this: the linear unit trains well at lr 0.1 on AND, oscillates at lr 0.5 (AND training error stuck at 2), and diverges at lr 1.0, where the weights grow to around ±250.

## Activation functions on a linearly separable problem

Perceptron on `make_blobs_2d` (200 points, two Gaussian clusters), 50 epochs. The notebook shows the raw output surface (`output()`) next to the decision boundary (`plot_decision_boundary`) for each activation.

| Activation | lr | First zero-error epoch | Final train accuracy | Output range |
|---|---|---|---|---|
| step | 0.1 | 2 | 100% | {0, 1} |
| step | 0.01 | 2 | 100% | {0, 1} |
| sigmoid | 0.1 | 2 | 100% | 0.000 to 1.000 |
| sigmoid | 0.01 | 2 | 100% | 0.002 to 0.999 |
| linear | 0.1 | never (1 per epoch) | 100% | -0.27 to 1.45 |
| linear | 0.01 | 2 | 100% | -0.21 to 1.32 |

**Observations**

- **Step** gives a hard 0/1 output. Its output surface is two flat regions with a cliff between them. It has no gradient, so it cannot be used with backpropagation, and it says nothing about how confident the model is.
- **Sigmoid** gives a smooth output between 0 and 1 that rises across the boundary. It can be read as the probability of class 1, and it has a gradient everywhere, so it can be trained by gradient descent.
- **Linear** gives an unbounded output (here below 0 and above 1). The delta rule then acts like least-squares regression on the 0/1 labels. Points that are already correct but far from the boundary still pull on the weights, so the boundary shifts more than it needs to. With lr 0.1 one sample kept being misclassified during training (the per-epoch count stayed at 1), although the final weights classify everything correctly.
- On this easy, separable problem all three end at 100% accuracy and draw almost the same straight boundary. A single perceptron always draws a straight line, whatever the activation.

**Which suits binary classification:** sigmoid. Its output is bounded to (0, 1) and reads as a probability. Its gradient lets the network learn by gradient descent, and it pairs naturally with binary cross-entropy loss. Step works only for the classical perceptron rule on separable data. Linear has no bounded output and is sensitive to the learning rate.

## Numerical stability

A large `|z|` makes `np.exp(-z)` overflow (for example `exp(1000)`), which raises warnings and can turn the loss into NaN. `sigmoid` clips `z` to [-500, 500] first. In float64, `sigmoid(±500)` already equals 1 or 0, so clipping changes nothing visible. `test_sigmoid_no_overflow` checks that `sigmoid([-1000, 1000])` returns exactly `[0, 1]` with no RuntimeWarning.

## Limitation

The perceptron only draws one straight line. On XOR (`src/toy_data.py`) no line separates the classes, so it can never reach zero errors. Stage 2B (Task 3) shows this and fixes it with a hidden layer.
