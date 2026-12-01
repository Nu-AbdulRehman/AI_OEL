# Part 5: Stage 3A/3B, PyTorch MLP on CIFAR-10

Code: `src/model.py`, `src/train.py`. Artifacts: `artifacts/best_model.pth`, `artifacts/history.json`.

## Architecture comparison (validation data only)

Each candidate was trained for 15 epochs with dropout 0.3 and the same seed (run by includeduck on CPU, PR #14):

| Hidden layers | Best val accuracy |
|---|---|
| 512 | 0.5398 |
| 1024 → 512 | **0.5664** |
| 1024 → 512 → 256 | 0.5616 |

Going from one hidden layer to two helps. A third layer adds parameters but no accuracy: a fully connected network has no notion of spatial locality, so extra depth mostly adds capacity to memorise. We keep **1024 → 512**.

## Hyperparameters and why

| Choice | Value | Reason |
|---|---|---|
| Activation | ReLU | No saturation for positive inputs, so gradients survive through several layers. Sigmoid (used in Stage 2) vanishes in deeper nets. |
| Normalization | BatchNorm1d after each Linear | Keeps pre-activations on a stable scale and allows lr 1e-3 without divergence. |
| Regularization | Dropout 0.3, weight decay 1e-4 | 3.7M parameters against 45k images overfits fast; both slow it down. |
| Optimizer | Adam, lr 1e-3 | Per-parameter adaptive steps. Converges in a few dozen epochs without tuning a schedule (compare the momentum and adaptive-LR results in Part 4). |
| Batch size | 128 | Standard trade-off between gradient noise and speed. |
| Early stopping | patience 8 on validation loss, max 60 epochs | Keeps the checkpoint with the lowest validation loss. |

## Training run (final model, 1024 → 512)

- Trained on CPU, about 10 s per epoch.
- **Best epoch: 16** (validation loss minimum, val accuracy 0.5614, train accuracy 0.6152).
- **Stopped at epoch 24** after 8 epochs without a lower validation loss.
- After epoch 16 the training loss kept falling while validation loss stayed flat around 1.25. The gap between train and validation accuracy widened from about 5 to 8 points: the start of overfitting, which is what early stopping is for.
