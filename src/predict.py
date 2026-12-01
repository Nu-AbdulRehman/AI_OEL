import os

import torch
from PIL import Image
from torchvision import transforms

from src.model import CifarMLP


def load_model(path="artifacts/best_model.pth"):
    """Load the Stage 3 checkpoint on the CPU. Returns (model in eval mode, checkpoint dict)."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"checkpoint not found: {path}")
    # map_location keeps GPU-trained checkpoints loadable on CPU-only servers
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = CifarMLP(hidden=tuple(cfg["hidden"]), dropout=cfg["dropout"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def preprocess_image(img: Image.Image, mean, std) -> torch.Tensor:
    """Any PIL image (RGBA, L, P, any size) -> normalized tensor of shape (1, 3, 32, 32)."""
    img = img.convert("RGB").resize((32, 32), Image.BILINEAR)
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    return tf(img).unsqueeze(0)


@torch.no_grad()
def predict_topk(model, x, classes, k=3):
    probs = torch.softmax(model(x), dim=1)[0]
    top = torch.topk(probs, k)
    return [(classes[i], float(p)) for p, i in zip(top.values, top.indices)]
