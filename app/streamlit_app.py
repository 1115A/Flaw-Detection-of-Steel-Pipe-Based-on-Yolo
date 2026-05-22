from pathlib import Path
import tempfile

import streamlit as st
from PIL import Image
from ultralytics import YOLO


def find_default_weights() -> Path:
    candidates = sorted(Path("runs").rglob("best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else Path("runs/train/steel_defect_yolo/weights/best.pt")


DEFAULT_WEIGHTS = find_default_weights()


@st.cache_resource
def load_model(path: str):
    return YOLO(path)


st.set_page_config(page_title="Steel Defect Detector", layout="wide")
st.title("Industrial Surface Defect Detector")

weights_path = st.sidebar.text_input("Weights", str(DEFAULT_WEIGHTS))
conf = st.sidebar.slider("Confidence", 0.05, 0.90, 0.25, 0.05)
imgsz = st.sidebar.select_slider("Image size", options=[320, 416, 512, 640], value=640)

if not Path(weights_path).exists():
    st.warning("Train a model first or update the weights path in the sidebar.")
    st.stop()

model = load_model(weights_path)
uploaded = st.file_uploader("Upload a surface image", type=["jpg", "jpeg", "png", "bmp"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Input")
        st.image(image, use_container_width=True)

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        image.save(tmp.name)
        result = model.predict(tmp.name, conf=conf, imgsz=imgsz, verbose=False)[0]

    plotted = result.plot()
    with col2:
        st.subheader("Detection")
        st.image(plotted, channels="BGR", use_container_width=True)

    rows = []
    for box in result.boxes:
        cls_id = int(box.cls.item())
        rows.append(
            {
                "class": model.names[cls_id],
                "confidence": round(float(box.conf.item()), 4),
                "xyxy": [round(float(x), 1) for x in box.xyxy[0].tolist()],
            }
        )
    st.subheader("Predictions")
    st.dataframe(rows, use_container_width=True)
