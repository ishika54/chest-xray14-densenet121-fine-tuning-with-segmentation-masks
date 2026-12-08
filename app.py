"""
Streamlit Research Prototype for ChestX-ray14 Classification & Anatomical Auditing.

Imports model definitions, segmentation, Grad-CAM, and constants from pipeline.py.
Loads existing checkpoints only (no training at startup) and processes uploaded images
strictly in memory without storing or transmitting them.
"""
from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from pipeline import (
    AnatomicalSegmenter,
    DenseNet121Classifier,
    STANDARD_DISEASES,
    compute_gradcam,
    load_config,
    resolve_device,
    resolve_paths,
)

st.set_page_config(page_title="ChestX-ray14 Research Prototype", layout="wide")
st.title("ChestX-ray14 Generalization Audit (Research Prototype)")
st.warning(
    "**Research Prototype Disclaimer:** This tool is for academic research and model auditing only. "
    "It is **not clinically validated** and must not be used for medical diagnosis or patient care. "
    "Uploaded images are processed strictly in memory and are never saved or uploaded externally."
)

BASE_DIR = Path(__file__).resolve().parent
cfg = load_config(BASE_DIR / "config.yaml")
paths = resolve_paths(cfg, BASE_DIR)
device = resolve_device(cfg)
img_size = int(cfg.get("data", {}).get("image_size", 224))

model_choice = st.sidebar.radio("Select Model", ["baseline", "anatomical"])
ckpt_path = paths["checkpoints_dir"] / model_choice / "best.pt"
thr_path = paths["outputs_dir"] / "evaluation" / f"thresholds_{model_choice}.json"

if not ckpt_path.exists():
    st.error(
        f"Checkpoint not found at `{ckpt_path}`. "
        f"Train the `{model_choice}` model first using `python pipeline.py train --model {model_choice}`."
    )
    st.stop()

if model_choice == "anatomical" and importlib.util.find_spec("torchxrayvision") is None:
    st.error(
        "Missing `torchxrayvision` dependency required for anatomical segmentation masks. "
        "Install it in your environment before running anatomical inference."
    )
    st.stop()


@st.cache_resource
def load_trained_model(path_str: str, mode: str) -> DenseNet121Classifier:
    ckpt = torch.load(path_str, map_location=device, weights_only=False)
    dropout = float(cfg.get("training", {}).get(f"dropout_{mode}", 0.3))
    model = DenseNet121Classifier(num_classes=len(STANDARD_DISEASES), dropout=dropout, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


@st.cache_resource
def load_segmenter() -> AnatomicalSegmenter:
    return AnatomicalSegmenter(device)


def load_thresholds(path: Path) -> Dict[str, float]:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {d: 0.5 for d in STANDARD_DISEASES}


uploaded_file = st.file_uploader("Upload a Chest X-ray (PNG/JPG)", type=["png", "jpg", "jpeg"])
if uploaded_file is None:
    st.info("Upload a chest radiograph above to inspect predictions and Grad-CAM.")
    st.stop()

# Strictly in-memory image decoding (no disk writes)
img_bytes = uploaded_file.getvalue()
with Image.open(io.BytesIO(img_bytes)) as im:
    im_gray = im.convert("L").resize((img_size, img_size), Image.Resampling.BILINEAR)
x_arr = np.array(im_gray, dtype=np.float32) / 255.0

model = load_trained_model(str(ckpt_path), model_choice)
thresholds = load_thresholds(thr_path)

lung_mask: Optional[np.ndarray] = None
heart_mask: Optional[np.ndarray] = None

if model_choice == "baseline":
    x_rgb = np.stack([(x_arr - 0.485) / 0.229, (x_arr - 0.456) / 0.224, (x_arr - 0.406) / 0.225], axis=0)
    x_tensor = torch.from_numpy(x_rgb.astype(np.float32))
else:
    seg = load_segmenter()
    with Image.open(io.BytesIO(img_bytes)) as im:
        arr_512 = np.array(im.convert("L").resize((512, 512), Image.Resampling.BILINEAR), dtype=np.float32)
    arr_norm = seg._xrv.datasets.normalize(arr_512, maxval=255.0)
    t_in = torch.from_numpy(arr_norm).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        logits_seg = seg.model(t_in)
        probs_seg = torch.sigmoid(logits_seg)
        lp = torch.maximum(probs_seg[:, seg.idx_left_lung], probs_seg[:, seg.idx_right_lung])
        hp = torch.maximum(probs_seg[:, seg.idx_heart], probs_seg[:, seg.idx_mediastinum])
        lp_s = torch.nn.functional.interpolate(lp.unsqueeze(1), size=(img_size, img_size), mode="bilinear", align_corners=False).squeeze().cpu().numpy()
        hp_s = torch.nn.functional.interpolate(hp.unsqueeze(1), size=(img_size, img_size), mode="bilinear", align_corners=False).squeeze().cpu().numpy()
    lung_mask = seg.refine_mask(lp_s >= 0.5, keep_top_k=2)
    heart_mask = seg.refine_mask(hp_s >= 0.5, keep_top_k=1)
    x_norm = (x_arr - 0.485) / 0.229
    x_tensor = torch.from_numpy(np.stack([x_norm, lung_mask.astype(np.float32), heart_mask.astype(np.float32)], axis=0))

with torch.no_grad():
    logits = model(x_tensor.unsqueeze(0).to(device))
    probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()

rows = []
for i, d in enumerate(STANDARD_DISEASES):
    thr = float(thresholds.get(d, 0.5))
    rows.append({
        "Disease": d,
        "Probability": round(float(probs[i]), 4),
        "Val Threshold": round(thr, 4),
        "Prediction": "Positive" if probs[i] >= thr else "Negative",
    })
pred_df = pd.DataFrame(rows).sort_values("Probability", ascending=False)

top_idx = int(np.argmax(probs))
selected_disease = st.sidebar.selectbox("Grad-CAM Target Disease", STANDARD_DISEASES, index=top_idx)
cam = compute_gradcam(model, x_tensor, STANDARD_DISEASES.index(selected_disease), device)

# Overlay Grad-CAM on grayscale image
heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
base_rgb = np.stack([x_arr, x_arr, x_arr], axis=-1)
overlay = np.clip(0.55 * base_rgb + 0.45 * heatmap, 0.0, 1.0)

col1, col2 = st.columns([1, 1])
with col1:
    st.subheader("14-Class Probabilities & Thresholded Predictions")
    st.dataframe(pred_df, use_container_width=True, hide_index=True)

with col2:
    st.subheader(f"Visual Audit ({selected_disease})")
    if model_choice == "anatomical" and lung_mask is not None and heart_mask is not None:
        c1, c2 = st.columns(2)
        c1.image(x_arr, caption="Original Grayscale", clamp=True, use_container_width=True)
        c2.image(overlay, caption=f"Grad-CAM ({selected_disease})", clamp=True, use_container_width=True)
        c3, c4 = st.columns(2)
        c3.image(lung_mask * 255, caption="Bilateral Lung Mask", clamp=True, use_container_width=True)
        c4.image(heart_mask * 255, caption="Heart + Mediastinum Mask", clamp=True, use_container_width=True)
    else:
        c1, c2 = st.columns(2)
        c1.image(x_arr, caption="Original Grayscale", clamp=True, use_container_width=True)
        c2.image(overlay, caption=f"Grad-CAM ({selected_disease})", clamp=True, use_container_width=True)
