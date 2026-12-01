import pytest
import torch
from PIL import Image

from src.data import CLASSES
from src.model import CifarMLP
from src.predict import load_model, predict_topk, preprocess_image

MEAN, STD = [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]


@pytest.mark.parametrize("img", [
    Image.new("RGBA", (40, 40), (10, 20, 30, 128)),
    Image.new("L", (32, 32), 100),
    Image.new("P", (16, 16)),
    Image.new("RGB", (4000, 3000), (200, 0, 0)),
])
def test_preprocess_modes(img):
    x = preprocess_image(img, MEAN, STD)
    assert x.shape == (1, 3, 32, 32)
    assert torch.isfinite(x).all()


def test_topk_sorted_and_sums():
    model = CifarMLP(hidden=(16,)).eval()
    x = torch.randn(1, 3, 32, 32)
    top = predict_topk(model, x, CLASSES, k=3)
    assert len(top) == 3
    assert [p for _, p in top] == sorted((p for _, p in top), reverse=True)
    assert torch.softmax(model(x), 1).sum().item() == pytest.approx(1.0, abs=1e-5)


def test_load_model_cpu(tmp_path):
    model = CifarMLP(hidden=(16,))
    path = tmp_path / "m.pth"
    torch.save({"model_state_dict": model.state_dict(), "config": model.config, "epoch": 1,
                "val_acc": 0.1, "mean": MEAN, "std": STD, "classes": list(CLASSES)}, path)
    loaded, ckpt = load_model(str(path))
    assert all(p.device.type == "cpu" for p in loaded.parameters())
    assert not loaded.training


def test_missing_checkpoint():
    with pytest.raises(FileNotFoundError, match="nope.pth"):
        load_model("nope.pth")
