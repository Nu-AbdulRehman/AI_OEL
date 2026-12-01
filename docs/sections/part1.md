# Stage 1: Problem Exploration and Experimental Design

## Problem and dataset

The task is object recognition: given a small colour photo, predict which of 10 object classes it shows (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck). We use **CIFAR-10**, a standard benchmark of 60,000 RGB images at 32x32 pixels, loaded with `torchvision.datasets.CIFAR10`.

We chose CIFAR-10 for three reasons:

- It is a real image-recognition problem, not a toy one, so the final MLP has to cope with real visual variation.
- It is small enough to train an MLP on a CPU in reasonable time.
- It shows where an MLP reaches its limits, which gives the analysis in Stage 3 something real to explain.

## Feature types

Each image is 3 x 32 x 32 = 3,072 numeric features, the red, green and blue intensity of every pixel. `ToTensor()` scales the intensities from 0-255 to [0, 1]. There are no categorical or missing values. An MLP flattens each image into one 3,072-long vector, so it does not know which pixels are neighbours. This is the main structural limitation of the approach.

## Class distribution

The dataset is perfectly balanced: 6,000 images per class, of which 5,000 are in the official training set and 1,000 in the official test set (`class_distribution()` in `src/data.py`). Because the classes are balanced, accuracy is a fair headline metric. We still report macro-averaged precision, recall and F1 so that weak classes are not hidden.

## Data-quality issues

- **Low resolution.** At 32x32, fine details such as ears, wheels or wings are only a few pixels.
- **Visually similar classes.** Cat/dog, automobile/truck and deer/horse share shapes and colours, so confusion between them is expected.
- **Background and pose variation.** Objects appear at different positions, scales and angles, often on cluttered backgrounds. An MLP cannot share what it learns across positions, so this hurts it.
- **No missing or corrupt values**, so no cleaning step is needed.

## Linear or nonlinear decision boundaries

The boundaries are expected to be **highly nonlinear**. The same class can look very different (a red car and a white car seen from the side or the front), and different classes can have very similar pixel statistics. No single hyperplane in the 3,072-dimensional pixel space separates them. A single-layer perceptron is therefore not enough, and hidden layers with nonlinear activations are needed. Stage 2 shows the same principle on XOR.

## Preprocessing and data split

| Subset | Size | Source | Used for |
|---|---|---|---|
| Train | 45,000 | official train set | updating weights |
| Validation | 5,000 | official train set | early stopping, checkpointing, choosing the architecture |
| Test | 10,000 | official test set | final evaluation only, once |

- The split uses `random_split` with seed 42, so every member gets the same split.
- Each channel is normalized as `(x - mean) / std`. The per-channel mean and std are computed **from the 45,000 training images only**, then applied unchanged to validation and test, so no information leaks from the held-out data. Normalized inputs keep the pre-activations of the first layer in a sensible range, which speeds up and stabilizes training.

## Proposed architecture and influencing factors

The final model is a fully connected MLP: input 3,072, then hidden layers (candidates 512; 1024-512; 1024-512-256), then 10 output logits. Factors expected to influence learning:

- the number and width of hidden layers (capacity versus overfitting)
- the activation function (ReLU avoids the vanishing gradients that sigmoid causes in deeper networks)
- the learning rate and optimizer (Adam, and SGD with momentum, explored in Stage 2C)
- regularization (dropout, weight decay) and batch normalization
- when training stops (early stopping on validation loss)

## Experiments and evaluation measures

- **Stage 2 (synthetic data):** perceptron learning rates on AND/OR, step versus sigmoid versus linear activations, perceptron versus MLP on XOR, a manual backprop check, momentum on versus off, and fixed versus adaptive learning rate. These are compared through errors per epoch, loss curves and decision-boundary plots.
- **Stage 3 (CIFAR-10):** a comparison of architectures on validation accuracy, then final training with early stopping. The final model is evaluated on the test set with accuracy, macro precision, recall and F1, a per-class report and a confusion matrix, plus training and validation loss and accuracy curves.
