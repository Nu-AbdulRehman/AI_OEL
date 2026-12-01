# CIFAR-10 Perceptron & MLP OEL Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the Week 15 OEL: from-scratch NumPy perceptron/MLP experiments (Stage 2), a PyTorch MLP image classifier for CIFAR-10 (Stages 1 and 3), one executed notebook, and a Streamlit app that serves the final model and can be deployed.

**Architecture:** All logic lives in tested Python modules under `src/`. One notebook, `OEL.ipynb`, imports those modules, runs every experiment and keeps the outputs. `app/streamlit_app.py` is a thin UI over `src/predict.py` and loads the checkpoint saved by Stage 3, so deployment needs no dataset download.

**Tech Stack:** Python 3.11, NumPy (Stage 2, from scratch), PyTorch + torchvision (Stage 3), scikit-learn (metrics only), matplotlib, Streamlit, pytest.

**Spec:** `docs/OEL.pdf` (task) and `docs/Lab Manual (1).pdf` (reference pipeline). Team workflow (issues, claiming, PRs, reviews): `AGENTS.md`.

## Global Constraints

- Dataset: CIFAR-10 (60,000 32x32 RGB images, 10 classes) via `torchvision.datasets.CIFAR10`, downloaded to `data/` (git-ignored).
- Split: official 50,000 train images split into 45,000 train / 5,000 validation with `random_split(..., generator=torch.Generator().manual_seed(42))`. The official 10,000 test images are used once, for final evaluation only.
- Seed 42 everywhere (`np.random.default_rng(42)`, `torch.manual_seed(42)`).
- Normalization statistics (per-channel mean/std) are computed from the 45,000 training images only.
- Stage 2 code uses NumPy only. No PyTorch/sklearn inside `src/perceptron.py`, `src/toy_data.py`, `src/mlp_numpy.py`, `src/optim_numpy.py`.
- Stage 3 model is an MLP (fully connected layers only, no convolutions), as the OEL title requires.
- Every notebook cell executed, outputs kept.
- No Claude/Anthropic attribution in commits, PRs or issues (see `CLAUDE.md`).
- Work happens on each member's `dev/<login>` branch, merged to `main` by PR, following `AGENTS.md` (one issue per task below, one open PR per branch).

## Work Split (proposed, confirm in review)

| Part | Owner branch | Scope | Tasks |
|---|---|---|---|
| 1 | `dev/AbdulMoez-24i-3048-SE-B` | Repo scaffolding + Stage 1 (data, EDA, preprocessing) | 1 |
| 2 | `dev/Demidoga` | Stage 2A: toy data, perceptron, activations | 2 |
| 3 | `dev/MTH99910` | Stage 2B: XOR + NumPy MLP | 3 |
| 4 | `dev/i243130-coder` | Stage 2C: manual backprop check, momentum, adaptive LR | 4 |
| 5 | `dev/includeduck` | Stage 3A/3B: PyTorch MLP, training, early stopping, checkpoint | 5 |
| 6 | `dev/Nu-AbdulRehman` | Stage 3C: evaluation, Streamlit app, deployment, notebook assembly | 6, 7 |

Merge order: Task 1 first (everyone needs the scaffolding). Tasks 2-5 in parallel after it; Task 3 must merge before Task 4. Task 6 needs Task 5's checkpoint. Task 7 last.

Each owner also writes `docs/sections/partN.md`: the markdown observations for their notebook section (what was run, what the plots show, why), written after running their code.

## Review Focus

1. Test-set leakage: normalization stats or model selection touching validation/test data. Expected: stats from the 45k train split only; test loader used only in Task 6. (Test in Task 1.)
2. User uploads an RGBA PNG, a grayscale image, or a 4000x3000 photo to the app. Expected: converted to RGB, resized to 32x32, a prediction is shown. (Test in Task 6.)
3. App started before `artifacts/best_model.pth` exists. Expected: a clear error message in the page, not a traceback. (Test in Task 6.)
4. Large pre-activations overflow `np.exp` in sigmoid (warnings, NaN loss). Expected: finite outputs for |z| up to 1000. (Test in Task 2.)
5. Checkpoint trained on a GPU loaded on the CPU-only Streamlit server. Expected: loads with `map_location="cpu"`. (Test in Task 6.)

---

### Task 1: Scaffolding and Stage 1 data module (Part 1)

**Files:**
- Create: `requirements.txt`, `requirements-dev.txt`, `.gitignore`, `pytest.ini`, `src/__init__.py`, `src/data.py`, `tests/test_data.py`, `docs/sections/part1.md`

**Interfaces:**
- Produces (`src/data.py`):
  - `SEED: int = 42`
  - `CLASSES: tuple[str, ...]` = `("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")`
  - `load_cifar10(root: str = "data") -> tuple[Dataset, Dataset]` (raw 50k train, 10k test, `ToTensor()` only)
  - `split_train_val(full_train: Dataset, val_size: int = 5000, seed: int = SEED) -> tuple[Subset, Subset]`
  - `compute_channel_stats(ds: Dataset) -> tuple[list[float], list[float]]` (per-channel mean, std, each length 3)
  - `make_loaders(batch_size: int = 128, root: str = "data") -> dict` with keys `"train"`, `"val"`, `"test"` (DataLoaders, normalized) and `"mean"`, `"std"`
  - `class_distribution(ds: Dataset) -> dict[str, int]`

- [ ] **Step 1: Scaffolding.** `requirements.txt` (deployment, CPU torch): `--extra-index-url https://download.pytorch.org/whl/cpu`, `torch`, `torchvision`, `numpy`, `pillow`, `streamlit`. `requirements-dev.txt`: `-r requirements.txt`, `pytest`, `matplotlib`, `scikit-learn`, `jupyter`. `.gitignore`: `data/`, `__pycache__/`, `.ipynb_checkpoints/`, `.venv/`. `pytest.ini`: `testpaths = tests`, `pythonpath = .`, marker `slow` (tests that download CIFAR-10).
- [ ] **Step 2: Write failing tests** in `tests/test_data.py`, using a small fake `TensorDataset` of shape `(N, 3, 32, 32)` so they run without the download:
  - `test_split_sizes`: 100-item dataset, `val_size=20` gives lengths 80 and 20, no shared indices.
  - `test_split_is_deterministic`: two calls with seed 42 give identical `.indices`.
  - `test_channel_stats`: dataset where channel c is filled with value c/10 gives mean `[0.0, 0.1, 0.2]` (tolerance 1e-6) and std `[0, 0, 0]`.
  - `test_stats_use_train_only` (Review Focus 1): `make_loaders` with a monkeypatched `load_cifar10` whose test images are all 1.0 and train images all 0.0 returns mean `[0, 0, 0]`.
  - `test_class_distribution` (`@pytest.mark.slow`): real CIFAR-10 train set has 5000 images in every class.
- [ ] **Step 3: Run** `pytest tests/test_data.py -m "not slow" -v`. Expected: FAIL, `ModuleNotFoundError: src.data`.
- [ ] **Step 4: Implement `src/data.py`.** `make_loaders` computes stats on the train subset, then applies `transforms.Normalize(mean, std)` to train/val/test; train loader `shuffle=True`, others `shuffle=False`.
- [ ] **Step 5: Run** `pytest -m "not slow" -v` then `pytest -m slow -v`. Expected: all PASS.
- [ ] **Step 6: Write `docs/sections/part1.md`:** problem (10-class object recognition), why CIFAR-10, feature type (3072 raw pixel intensities), class balance, data-quality notes (low resolution, background clutter, similar classes such as cat/dog), split and normalization choices, why the boundary is expected to be highly nonlinear, proposed metrics (accuracy, macro precision/recall/F1, confusion matrix).
- [ ] **Step 7: Commit** `feat: add project scaffolding and CIFAR-10 data module`.

### Task 2: Toy data, perceptron and activations (Part 2, Stage 2A)

**Files:**
- Create: `src/toy_data.py`, `src/perceptron.py`, `tests/test_perceptron.py`, `docs/sections/part2.md`

**Interfaces:**
- Produces (`src/toy_data.py`): `AND`, `OR`, `XOR` as `tuple[np.ndarray, np.ndarray]` (X shape (4, 2), y shape (4,)); `make_blobs_2d(n: int = 200, seed: int = 42)` (two linearly separable Gaussian clusters); `make_moons_2d(n: int = 200, noise: float = 0.1, seed: int = 42)` (nonlinear). Both return `(X: (n, 2) float, y: (n,) int in {0, 1})`.
- Produces (`src/perceptron.py`):
  - `step(z) -> np.ndarray`, `sigmoid(z) -> np.ndarray`, `linear(z) -> np.ndarray`
  - `class Perceptron(lr: float = 0.1, activation: str = "step", epochs: int = 20, seed: int = 42)` with `fit(X, y) -> list[int]` (misclassifications per epoch), `predict(X) -> np.ndarray` (0/1), `output(X) -> np.ndarray` (raw activation output)
  - `convergence_epoch(errors: list[int]) -> int | None` (first epoch with 0 errors, 1-based)
  - `plot_decision_boundary(predict_fn, X, y, ax, title: str) -> None`

- [ ] **Step 1: Write failing tests:** `test_learns_and`, `test_learns_or` (all 4 predictions correct after 20 epochs, lr 0.1); `test_convergence_epoch` (`[3, 1, 0, 0]` gives 3, `[2, 1]` gives None); `test_sigmoid_no_overflow` (Review Focus 4: `sigmoid(np.array([-1000., 1000.]))` is finite and equals `[0, 1]` within 1e-12, no RuntimeWarning); `test_blobs_separable` (step perceptron reaches 0 errors on `make_blobs_2d`).
- [ ] **Step 2: Run** `pytest tests/test_perceptron.py -v`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement.** Step activation uses the classical rule `w += lr * (y - y_hat) * x`. Sigmoid and linear use the delta rule `w += lr * (y - out) * f'(z) * x`, with `f'(z) = 1` for linear; prediction threshold 0.5 for both. Sigmoid uses `np.clip(z, -500, 500)`. Weights start at zero for step, `rng.normal(0, 0.01)` for the others.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Write `docs/sections/part2.md`** from these runs: learning rates `[0.001, 0.01, 0.1, 1.0]` on AND and OR (errors-per-epoch plot, convergence epochs table); the three activations on `make_blobs_2d` (output surface and decision boundary side by side), and which suits binary classification and why.
- [ ] **Step 6: Commit** `feat: add NumPy perceptron and activation experiments`.

### Task 3: XOR and from-scratch MLP (Part 3, Stage 2B)

**Files:**
- Create: `src/mlp_numpy.py`, `tests/test_mlp_numpy.py`, `docs/sections/part3.md`

**Interfaces:**
- Consumes: `XOR`, `make_moons_2d` from `src/toy_data.py`; `Perceptron`, `sigmoid`, `plot_decision_boundary` from `src/perceptron.py`.
- Produces (`src/mlp_numpy.py`):
  - `class MLP(layer_sizes: list[int], lr: float = 0.5, momentum: float = 0.0, seed: int = 42)`, sigmoid on every layer, binary cross-entropy loss. Attributes `W: list[np.ndarray]`, `b: list[np.ndarray]` (`W[l]` shape `(n_in, n_out)`, `b[l]` shape `(1, n_out)`).
  - `forward(X) -> np.ndarray` (caches activations in `self.cache`)
  - `loss(y_hat, y) -> float` (mean BCE, `y_hat` clipped to `[1e-12, 1 - 1e-12]`)
  - `backward(y) -> tuple[list[np.ndarray], list[np.ndarray]]` (dW, db, same shapes as W, b)
  - `update(dW, db) -> None` (velocity `v = momentum * v - lr * grad; param += v`)
  - `fit(X, y, epochs: int, lr_schedule: Callable[[int, float], float] | None = None) -> list[float]` (full-batch; loss per epoch; if `lr_schedule` is given, `self.lr = lr_schedule(epoch, last_loss)` before each update)
  - `predict(X) -> np.ndarray` (0/1, threshold 0.5)

- [ ] **Step 1: Write failing tests:** `test_perceptron_fails_xor` (step `Perceptron`, 100 epochs: errors never reach 0); `test_mlp_learns_xor` (`MLP([2, 4, 1], lr=0.5)`, 10000 epochs, predicts `[0, 1, 1, 0]`); `test_gradient_check` (`MLP([2, 3, 1])` on XOR: each analytic dW entry matches the central-difference numerical gradient with eps 1e-5, absolute error < 1e-6); `test_loss_decreases` (final loss < first loss on `make_moons_2d`).
- [ ] **Step 2: Run** `pytest tests/test_mlp_numpy.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Weight init `rng.normal(0, 1/sqrt(n_in))`, biases zero. Output delta for sigmoid + BCE is `y_hat - y`, divided by batch size.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Write `docs/sections/part3.md`:** XOR plot with the perceptron's best line, MLP decision boundary on XOR and moons, hidden-unit activations showing how the hidden layer remaps XOR into a separable space, and loss curves comparing perceptron and MLP.
- [ ] **Step 6: Commit** `feat: add NumPy MLP with backpropagation for XOR`.

### Task 4: Manual backprop check and optimization strategies (Part 4, Stage 2C)

**Files:**
- Create: `src/optim_numpy.py`, `tests/test_optim_numpy.py`, `docs/sections/part4.md`

**Interfaces:**
- Consumes: `MLP` (Task 3), `XOR`, `make_moons_2d` (Task 2).
- Produces (`src/optim_numpy.py`):
  - `manual_output_weight_update(mlp: MLP, x: np.ndarray, y: float, j: int) -> dict` for the weight from hidden unit `j` to the single output, on one sample. Computed with explicit scalar chain-rule arithmetic (no call to `mlp.backward`). Returns keys `"z_out"`, `"y_hat"`, `"delta"`, `"a_j"`, `"grad"`, `"w_old"`, `"w_new"`.
  - `step_decay(lr0: float, drop: float = 0.5, every: int = 1000) -> Callable[[int, float], float]`
  - `class BoldDriver(lr0: float, up: float = 1.05, down: float = 0.5)`, callable `(epoch, loss) -> float`: lr grows by `up` when the loss fell, shrinks by `down` when it rose.
  - `compare_runs(configs: dict[str, dict], X, y, layer_sizes: list[int], epochs: int, seed: int = 42) -> dict[str, list[float]]` (each config is MLP kwargs plus optional `"lr_schedule"`; same seed for every run)

- [ ] **Step 1: Write failing tests:** `test_manual_update_matches_backward` (`MLP([2, 2, 1], lr=0.5)`, sample `x=[1, 0]`, `y=1`, `j=0`: `grad` equals `mlp.backward` dW entry within 1e-10 and `w_new == w_old - 0.5 * grad`); `test_step_decay` (`step_decay(1.0, 0.5, 10)` gives 1.0 at epoch 9, 0.5 at 10, 0.25 at 20); `test_bold_driver` (losses 1.0, 0.8, 0.9 give lr 1.0, 1.05, 0.525); `test_same_seed_same_init` (two configs differing only in momentum start from identical first-epoch loss).
- [ ] **Step 2: Run** `pytest tests/test_optim_numpy.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Write `docs/sections/part4.md`:** the hand calculation table (each quantity with its formula and value) next to the NumPy output; learning curves on moons for momentum `0.0` vs `0.9` (lr 0.1, 5000 epochs); fixed lr vs `step_decay` vs `BoldDriver`; epochs to reach loss 0.1 for each; interpretation.
- [ ] **Step 6: Commit** `feat: add backprop verification and optimizer experiments`.

### Task 5: PyTorch CIFAR-10 MLP, training and checkpointing (Part 5, Stage 3A/3B)

**Files:**
- Create: `src/model.py`, `src/train.py`, `tests/test_model_train.py`, `artifacts/best_model.pth`, `artifacts/history.json`, `docs/sections/part5.md`

**Interfaces:**
- Consumes: `make_loaders`, `SEED`, `CLASSES` (Task 1).
- Produces:
  - `src/model.py`: `class CifarMLP(nn.Module)(hidden: tuple[int, ...] = (1024, 512, 256), dropout: float = 0.3)`. Flatten 3072, then per hidden layer Linear, BatchNorm1d, ReLU, Dropout; output Linear to 10 logits (no softmax).
  - `src/train.py`:
    - `run_epoch(model, loader, criterion, optimizer=None, device="cpu") -> tuple[float, float]` (loss, accuracy; same contract as the lab manual)
    - `train(model, loaders: dict, max_epochs: int = 60, patience: int = 8, lr: float = 1e-3, weight_decay: float = 1e-4, ckpt_path: str = "artifacts/best_model.pth", device: str = "cpu") -> dict[str, list[float]]` (Adam; history keys `train_loss`, `val_loss`, `train_acc`, `val_acc`)
    - Checkpoint dict keys: `epoch`, `model_state_dict`, `optimizer_state_dict`, `val_loss`, `val_acc`, `config` (`{"hidden": ..., "dropout": ...}`), `mean`, `std`, `classes`.
    - `compare_architectures(configs: list[dict], loaders: dict, epochs: int = 15, device: str = "cpu") -> dict[str, float]` (best validation accuracy per config; validation data only)

- [ ] **Step 1: Write failing tests** on a fake 64-image loader dict: `test_output_shape` (batch of 8 gives `(8, 10)`); `test_run_epoch_eval_no_update` (parameters unchanged when `optimizer=None`); `test_checkpoint_saved_with_keys` (after `train(..., max_epochs=2)` the file exists with all keys above); `test_early_stopping` (with a criterion that returns a constant val loss, training stops after `patience + 1` epochs).
- [ ] **Step 2: Run** `pytest tests/test_model_train.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Checkpoint is saved whenever val loss reaches a new minimum; stop when val loss has not improved for `patience` epochs or at `max_epochs`.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Run the real experiments.** `compare_architectures` on `[{"hidden": (512,)}, {"hidden": (1024, 512)}, {"hidden": (1024, 512, 256)}]` with dropout 0.3, then `train` the winner to completion. Commit `artifacts/best_model.pth` (about 15 MB) and `artifacts/history.json`.
- [ ] **Step 6: Write `docs/sections/part5.md`:** architecture comparison table, chosen hyperparameters and their reasons (ReLU over sigmoid in deep layers, Adam, BatchNorm, dropout, weight decay), stopping epoch and best epoch.
- [ ] **Step 7: Commit** `feat: add CIFAR-10 MLP training pipeline and best checkpoint`.

### Task 6: Evaluation and Streamlit app (Part 6, Stage 3C + deployment)

**Files:**
- Create: `src/evaluate.py`, `src/predict.py`, `app/streamlit_app.py`, `app/samples/<class>.png` (10 test images, one per class), `tests/test_predict.py`, `README.md`

**Interfaces:**
- Consumes: `CifarMLP` (Task 5), checkpoint keys (Task 5), `make_loaders`, `CLASSES` (Task 1).
- Produces:
  - `src/predict.py`: `load_model(path: str = "artifacts/best_model.pth") -> tuple[CifarMLP, dict]` (always `map_location="cpu"`, model in eval mode; returns the checkpoint dict too); `preprocess_image(img: PIL.Image.Image, mean, std) -> torch.Tensor` (shape `(1, 3, 32, 32)`); `predict_topk(model, x: torch.Tensor, classes, k: int = 3) -> list[tuple[str, float]]` (probabilities from softmax, descending).
  - `src/evaluate.py`: `evaluate(model, test_loader) -> dict` with `accuracy`, `precision_macro`, `recall_macro`, `f1_macro`, `report` (sklearn text), `confusion` (10x10 array); `plot_history(history) -> Figure`; `plot_confusion(cm, classes) -> Figure`; `show_misclassified(model, test_ds, n: int = 16) -> Figure`.

- [ ] **Step 1: Write failing tests:** `test_preprocess_modes` (Review Focus 2: RGBA, L, P mode and a 4000x3000 RGB image all give shape `(1, 3, 32, 32)` and finite values); `test_topk_sorted_and_sums` (top-3 descending, all 10 probabilities sum to 1 within 1e-5); `test_load_model_cpu` (Review Focus 5: a checkpoint saved from a model on any device loads with all parameters on CPU); `test_missing_checkpoint` (Review Focus 3: `load_model("nope.pth")` raises `FileNotFoundError` with the path in the message).
- [ ] **Step 2: Run** `pytest tests/test_predict.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `src/predict.py` and `src/evaluate.py`.** Preprocess: `img.convert("RGB")`, resize to 32x32 with `Image.BILINEAR`, `ToTensor`, `Normalize(mean, std)` taken from the checkpoint.
- [ ] **Step 4: Implement `app/streamlit_app.py`.** Model loaded once with `@st.cache_resource`. Sidebar: model info (architecture, best val accuracy, test accuracy). Main: file uploader (png/jpg/jpeg) or a sample picker from `app/samples/`; shows the image, the predicted class and a top-3 probability bar chart. A missing checkpoint shows `st.error(...)` and `st.stop()`. A note explains that the model expects small, centred, single-object photos of the 10 classes.
- [ ] **Step 5: Run tests** `pytest -m "not slow" -v`. Expected: all PASS. Then run `streamlit run app/streamlit_app.py` and check upload, samples and the error path by hand.
- [ ] **Step 6: Deploy** to Streamlit Community Cloud from `main`: main file `app/streamlit_app.py`, Python 3.11, `requirements.txt` from the repo root. Put the public URL in `README.md`, with local run instructions.
- [ ] **Step 7: Write `docs/sections/part6.md`:** test metrics table, per-class report, confusion matrix and the most-confused class pairs, misclassified examples, overfitting/underfitting read from the curves, why an MLP plateaus on CIFAR-10 (no spatial weight sharing), limitations and improvements (CNN, augmentation).
- [ ] **Step 8: Commit** `feat: add evaluation, prediction module and Streamlit app`.

### Task 7: Notebook assembly and final report (Part 6, with all members)

**Files:**
- Create: `OEL.ipynb`

- [ ] **Step 1: Build `OEL.ipynb`** with sections in order: Stage 1 (Task 1), 2A (Task 2), 2B (Task 3), 2C (Task 4), 3A/3B (Task 5, loading `artifacts/history.json` instead of retraining, plus one short live retrain cell for 2 epochs to show the loop), 3C (Task 6 evaluation on the test set, once), Conclusions, Limitations and Improvements. Markdown cells come from `docs/sections/part1.md` to `part6.md`.
- [ ] **Step 2: Execute everything** with `jupyter nbconvert --to notebook --execute --inplace OEL.ipynb`. Expected: exits 0; every code cell has outputs.
- [ ] **Step 3: Verify** the test set appears only in the Stage 3C section (search the notebook for `"test"` loader usage).
- [ ] **Step 4: Commit** `docs: add executed OEL notebook`.
