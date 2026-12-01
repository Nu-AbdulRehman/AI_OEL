import os
import sys

import streamlit as st
from PIL import Image, UnidentifiedImageError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.predict import load_model, predict_topk, preprocess_image  # noqa: E402

CKPT = os.path.join(ROOT, "artifacts", "best_model.pth")
SAMPLES = os.path.join(ROOT, "app", "samples")

st.set_page_config(page_title="CIFAR-10 MLP classifier")
st.title("CIFAR-10 MLP image classifier")


@st.cache_resource
def get_model():
    return load_model(CKPT)


try:
    model, ckpt = get_model()
except FileNotFoundError as e:
    st.error(f"Model checkpoint missing. Train it with `python -m src.train`. ({e})")
    st.stop()

with st.sidebar:
    st.header("Model")
    st.write(f"Hidden layers: {ckpt['config']['hidden']}, dropout {ckpt['config']['dropout']}")
    st.write(f"Best val accuracy: {ckpt['val_acc']:.3f} (epoch {ckpt['epoch']})")
    if "test_acc" in ckpt:
        st.write(f"Test accuracy: {ckpt['test_acc']:.3f}")

st.caption("Works best on small, centred photos of one object from: " + ", ".join(ckpt["classes"]) + ".")

upload = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
samples = sorted(f for f in os.listdir(SAMPLES) if f.endswith(".png")) if os.path.isdir(SAMPLES) else []
choice = st.selectbox("...or pick a sample", ["(none)"] + samples)

source = upload if upload is not None else (os.path.join(SAMPLES, choice) if choice != "(none)" else None)

img = None
if source is not None:
    try:
        img = Image.open(source)
        # Image.open only reads the header; load() decodes the pixels, so truncated files fail here too
        img.load()
    except (UnidentifiedImageError, OSError):
        st.error("That file could not be read as an image. Please upload a PNG or JPEG photo.")
        st.stop()

if img is not None:
    st.image(img, width=200)
    top = predict_topk(model, preprocess_image(img, ckpt["mean"], ckpt["std"]), ckpt["classes"], k=3)
    st.subheader(f"Prediction: {top[0][0]} ({top[0][1]:.1%})")
    st.bar_chart({name: p for name, p in top})
