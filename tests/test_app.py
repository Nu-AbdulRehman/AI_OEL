import os
import shutil

import pytest
import torch
from PIL import Image

from src.data import CLASSES
from src.model import CifarMLP

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app", "streamlit_app.py")


@pytest.fixture
def app_dir(tmp_path):
    # a throwaway copy of the app with a tiny checkpoint, so the real artifacts/ and app/samples/ are never touched
    (tmp_path / "app" / "samples").mkdir(parents=True)
    (tmp_path / "artifacts").mkdir()
    shutil.copy(APP, tmp_path / "app" / "streamlit_app.py")
    model = CifarMLP(hidden=(16,))
    torch.save(
        {"model_state_dict": model.state_dict(), "config": model.config, "epoch": 1, "val_acc": 0.5,
         "mean": [0.5] * 3, "std": [0.25] * 3, "classes": list(CLASSES)},
        tmp_path / "artifacts" / "best_model.pth",
    )
    return tmp_path


def run_with_sample(app_dir, name):
    at = AppTest.from_file(str(app_dir / "app" / "streamlit_app.py"), default_timeout=60).run()
    at.selectbox[0].select(name).run()
    return at


def test_valid_image_predicts(app_dir):
    Image.new("RGBA", (64, 64), (200, 10, 10, 128)).save(app_dir / "app" / "samples" / "red.png")
    at = run_with_sample(app_dir, "red.png")
    assert not at.exception
    assert not at.error
    assert at.subheader[0].value.startswith("Prediction:")


@pytest.mark.parametrize("content", [b"this is not an image", b"\x89PNG\r\n\x1a\n" + b"\x00" * 20])
def test_unreadable_image_shows_error(app_dir, content):
    # plain text named .png, and a PNG cut off right after its signature
    (app_dir / "app" / "samples" / "broken.png").write_bytes(content)
    at = run_with_sample(app_dir, "broken.png")
    assert not at.exception
    assert "could not be read as an image" in at.error[0].value
    assert not at.subheader


@pytest.mark.parametrize("side", [7000, 20000])
def test_oversized_image_shows_error(app_dir, side):
    # 1-bit PNGs stay small on disk but claim 49M (Pillow's warning range) or 400M pixels (its error range)
    Image.new("1", (side, side)).save(app_dir / "app" / "samples" / "huge.png")
    at = run_with_sample(app_dir, "huge.png")
    assert not at.exception
    assert "too large" in at.error[0].value
    assert not at.subheader
