"""Handwritten Digit Recognizer: Gradio sketchpad app (Altrion ML track, Week 4).

A CNN trained with PyTorch on MNIST (with rotation/shift augmentation). For deployment the
trained weights are stored in model_weights.npz and the forward pass is re-implemented in
NumPy, so the app does not need PyTorch and fits on a small free server.
"""
import os
import numpy as np
import gradio as gr
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageFilter

# ---------------- Model: NumPy forward pass of the trained CNN ----------------
W = np.load("model_weights.npz")

def conv3x3_same(x, w, b):
    """x: (C_in, H, W), w: (C_out, C_in, 3, 3), b: (C_out,) -> (C_out, H, W). Same as nn.Conv2d(padding=1)."""
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    windows = sliding_window_view(padded, (3, 3), axis=(1, 2))          # (C_in, H, W, 3, 3)
    return np.einsum("chwij,ocij->ohw", windows, w) + b[:, None, None]

def relu(x):
    return np.maximum(x, 0)

def maxpool2(x):
    c, h, w = x.shape
    return x.reshape(c, h // 2, 2, w // 2, 2).max(axis=(2, 4))

def forward(img28):
    """img28: normalized (28, 28) float array -> 10 raw scores."""
    x = img28[None].astype(np.float32)                                  # (1, 28, 28)
    x = maxpool2(relu(conv3x3_same(x, W["conv1_w"], W["conv1_b"])))     # (32, 14, 14)
    x = maxpool2(relu(conv3x3_same(x, W["conv2_w"], W["conv2_b"])))     # (64, 7, 7)
    x = x.reshape(-1)                                                   # (3136,)
    return W["fc_w"] @ x + W["fc_b"]                                    # (10,)

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

# ---------------- Preprocessing: make a drawing look like an MNIST digit ----------------
def to_gray(drawing):
    """Accepts an image array or a dict with a 'composite' image; returns grayscale (white = 255)."""
    if isinstance(drawing, dict):
        drawing = drawing.get("composite")
    if drawing is None:
        return None
    arr = np.array(drawing).astype(np.float32)
    if arr.ndim == 3 and arr.shape[2] == 4:
        alpha = arr[..., 3:4] / 255.0
        arr = arr[..., :3] * alpha + 255.0 * (1 - alpha)
    if arr.ndim == 3:
        arr = arr[..., :3].mean(axis=2)
    return arr

def preprocess(drawing):
    """Returns a 28x28 float array in [0,1] (white digit on black), or None if the canvas is blank."""
    gray = to_gray(drawing)
    if gray is None:
        return None
    ink = 255.0 - gray
    ink[ink < 30] = 0
    if ink.max() == 0:
        return None

    rows = np.where(ink.max(axis=1) > 0)[0]
    cols = np.where(ink.max(axis=0) > 0)[0]
    crop = ink[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    h, w = crop.shape

    # Match MNIST's stroke thickness (about 12% of the digit's size): measure the drawn stroke
    # width, then thicken thin strokes or thin out very thick ones so loops (6, 8, 9, 0) stay open.
    img = Image.fromarray(crop.astype(np.uint8))
    mask = np.array(img) > 0
    edge = mask & ~(np.array(img.point(lambda v: 255 if v > 0 else 0).filter(ImageFilter.MinFilter(3))) > 0)
    stroke = 2.0 * mask.sum() / max(edge.sum(), 1)
    target = 0.12 * max(h, w)
    if stroke < 0.8 * target:
        d = int(round((target - stroke) / 2))
        if d >= 1:
            img = img.filter(ImageFilter.MaxFilter(2 * d + 1))
    elif stroke > 1.25 * target:
        d = int(round((stroke - target) / 2))
        if d >= 1:
            img = img.filter(ImageFilter.MinFilter(2 * d + 1))

    scale = 20.0 / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    small = np.array(img.resize((new_w, new_h), Image.LANCZOS), dtype=np.float32)
    small = small / small.max() * 255.0

    ys, xs = np.indices(small.shape)
    cy = (ys * small).sum() / small.sum()
    cx = (xs * small).sum() / small.sum()
    top = int(min(max(round(14 - cy), 0), 28 - new_h))
    left = int(min(max(round(14 - cx), 0), 28 - new_w))
    canvas = np.zeros((28, 28), dtype=np.float32)
    canvas[top:top + new_h, left:left + new_w] = small
    return canvas / 255.0

# ---------------- Prediction ----------------
def predict_top3(drawing):
    img = preprocess(drawing)
    if img is None:
        return None, None
    x = (img - 0.1307) / 0.3081                      # same normalization as training
    probs = softmax(forward(x))
    top_i = np.argsort(probs)[::-1][:3]
    top3 = {str(int(i)): float(probs[i]) for i in top_i}
    return top3, img

def run_app(drawing):
    top3, img = predict_top3(drawing)
    if top3 is None:
        return None, None
    preview = np.kron((img * 255).astype(np.uint8), np.ones((8, 8), dtype=np.uint8))
    return top3, preview

# ---------------- Interface ----------------
brush = gr.Brush(default_size=12, colors=["#000000"], color_mode="fixed")
try:
    sketch = gr.Sketchpad(label="Draw a digit (0-9) here", brush=brush, canvas_size=(280, 280))
except Exception:
    sketch = gr.ImageEditor(label="Draw a digit (0-9) here", brush=brush, canvas_size=(280, 280),
                            sources=(), type="numpy")

with gr.Blocks() as demo:
    gr.Markdown("# Handwritten Digit Recognizer\nDraw a digit from 0 to 9, then click **Predict**. "
                "A CNN trained on MNIST (with rotation/shift augmentation) shows its top-3 guesses.")
    with gr.Row():
        with gr.Column():
            sketch.render()
            btn = gr.Button("Predict", variant="primary")
        with gr.Column():
            label = gr.Label(num_top_classes=3, label="Top-3 predictions")
            preview_img = gr.Image(label="What the model sees (28x28)", image_mode="L")
    btn.click(run_app, inputs=sketch, outputs=[label, preview_img])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
