"""Optional Streamlit web demo for Safety Helmet Detection (YOLOv8)."""

from pathlib import Path
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "best.pt"

st.set_page_config(page_title="Safety Helmet Detection — YOLOv8", layout="centered")
st.title("Safety Helmet Detection (YOLOv8)")
st.write("Upload an image to detect `person`, `helmet`, and `no_helmet`.")

conf = st.slider("Confidence threshold", 0.10, 0.90, 0.35, 0.05)
uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png", "webp"])

if uploaded and MODEL_PATH.exists():
    model = YOLO(str(MODEL_PATH))
    img = Image.open(uploaded).convert("RGB")
    res = model.predict(np.array(img), conf=conf, verbose=False)[0]
    annotated_bgr = res.plot()
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    st.image(annotated_rgb, caption="Detections", use_container_width=True)
    for b in res.boxes:
        cls_name = model.names[int(b.cls[0])]
        score = float(b.conf[0])
        st.write(f"- **{cls_name}**: `{score:.2f}`")
elif uploaded:
    st.warning(f"Trained weights not found at `{MODEL_PATH}`. Train in Colab and copy `best.pt` first.")
