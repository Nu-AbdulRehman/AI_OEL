import torch
from torch.utils.data import DataLoader, TensorDataset

from src.data import CLASSES
from src.model import CifarMLP
from src.train import compare_architectures, run_epoch, train

CKPT_KEYS = {
    "epoch", "model_state_dict", "optimizer_state_dict", "val_loss", "val_acc",
    "config", "mean", "std", "classes",
}


def fake_loaders(n=64, batch_size=16):
    # small stand-in for the CIFAR-10 loaders so the tests run without the download
    torch.manual_seed(0)
    ds = TensorDataset(torch.randn(n, 3, 32, 32), torch.arange(n) % 10)
    return {
        "train": DataLoader(ds, batch_size=batch_size, shuffle=True),
        "val": DataLoader(ds, batch_size=batch_size, shuffle=False),
        "mean": [0.5, 0.5, 0.5],
        "std": [0.25, 0.25, 0.25],
    }


def test_output_shape():
    model = CifarMLP().eval()
    assert model(torch.randn(8, 3, 32, 32)).shape == (8, 10)


def test_mlp_has_no_convolutions():
    assert not any(isinstance(m, torch.nn.Conv2d) for m in CifarMLP().modules())


def test_run_epoch_eval_no_update():
    model = CifarMLP(hidden=(32,))
    before = [p.clone() for p in model.parameters()]
    loss, acc = run_epoch(model, fake_loaders()["val"], torch.nn.CrossEntropyLoss())
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
    assert loss > 0
    assert 0.0 <= acc <= 1.0


def test_run_epoch_train_updates():
    model = CifarMLP(hidden=(32,))
    before = [p.clone() for p in model.parameters()]
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    run_epoch(model, fake_loaders()["train"], torch.nn.CrossEntropyLoss(), optimizer)
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_checkpoint_saved_with_keys(tmp_path):
    ckpt_path = tmp_path / "best.pth"
    model = CifarMLP(hidden=(64, 32), dropout=0.2)
    history = train(model, fake_loaders(), max_epochs=2, ckpt_path=str(ckpt_path), verbose=False)
    assert ckpt_path.exists()
    ckpt = torch.load(ckpt_path, map_location="cpu")
    assert set(ckpt) == CKPT_KEYS
    assert ckpt["config"] == {"hidden": [64, 32], "dropout": 0.2}
    assert ckpt["classes"] == list(CLASSES)
    assert ckpt["mean"] == [0.5, 0.5, 0.5]
    assert ckpt["val_loss"] == min(history["val_loss"])
    assert set(history) == {"train_loss", "val_loss", "train_acc", "val_acc"}
    assert all(len(v) == 2 for v in history.values())


def test_checkpoint_rebuilds_model(tmp_path):
    ckpt_path = tmp_path / "best.pth"
    train(CifarMLP(hidden=(32,)), fake_loaders(), max_epochs=1, ckpt_path=str(ckpt_path), verbose=False)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    rebuilt = CifarMLP(**ckpt["config"])
    rebuilt.load_state_dict(ckpt["model_state_dict"])


def test_early_stopping(tmp_path):
    # the loss never changes, so only epoch 1 counts as an improvement
    def constant_loss(logits, labels):
        return logits.sum() * 0 + 1.0

    history = train(
        CifarMLP(hidden=(16,)), fake_loaders(), max_epochs=50, patience=3,
        ckpt_path=str(tmp_path / "best.pth"), criterion=constant_loss, verbose=False,
    )
    assert len(history["val_loss"]) == 3 + 1


def test_compare_uses_validation_only():
    loaders = fake_loaders()
    # a test loader that fails if anything reads it
    loaders["test"] = None
    configs = [{"hidden": (16,)}, {"hidden": (32, 16)}]
    results = compare_architectures(configs, loaders, epochs=1, verbose=False)
    assert set(results) == {"16", "32-16"}
    assert all(0.0 <= v <= 1.0 for v in results.values())
