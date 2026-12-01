import os
import sys
import warnings

import streamlit as st
from PIL import Image, UnidentifiedImageError

# Largest image the app will decode. A 4000x3000 photo is 12M pixels; anything far bigger is
# most likely a "decompression bomb" (a tiny file whose header claims a huge image) and would
# use hundreds of MB of RAM on the free server even though it is resized to 32x32 straight away.
Image.MAX_IMAGE_PIXELS = 40_000_000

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
        with warnings.catch_warnings():
            # Pillow only warns between MAX_IMAGE_PIXELS and twice that; treat the warning as an error too
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            img = Image.open(source)
            # Image.open only reads the header; load() decodes the pixels, so truncated files fail here too
            img.load()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        st.error("That image is too large. Please upload a photo under 40 megapixels.")
        st.stop()
    except (UnidentifiedImageError, OSError):
        st.error("That file could not be read as an image. Please upload a PNG or JPEG photo.")
        st.stop()

if img is not None:
    st.image(img, width=200)
    top = predict_topk(model, preprocess_image(img, ckpt["mean"], ckpt["std"]), ckpt["classes"], k=3)
    st.subheader(f"Prediction: {top[0][0]} ({top[0][1]:.1%})")
    st.bar_chart({name: p for name, p in top})
