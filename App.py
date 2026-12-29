import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2

st.set_page_config(page_title="Helmet Detection", layout="centered")
st.title("Helmet Detection System")
st.write("Upload an image of bike riders. The model will detect Helmet and No Helmet cases.")

@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()
conf = st.slider("Confidence threshold", 0.1, 0.9, 0.35, 0.05)
uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)
    results = model.predict(np.array(image), conf=conf, verbose=False)[0]
    annotated = results.plot()
    annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    st.image(annotated, caption="Detection result", use_container_width=True)
    st.subheader("Detections")
    if len(results.boxes) == 0:
        st.warning("No Helmet or No Helmet object detected. Try a lower confidence threshold.")
    for box in results.boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        score = float(box.conf[0])
        st.write(f"- **{label}**: {score:.2f}")
