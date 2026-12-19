from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image, ImageOps

from vision import COLORS, NAMES, boxes, classify, damaged_area, draw_boxes, overlay, prepare

ROOT = Path(__file__).resolve().parents[1]


@st.cache_resource(show_spinner="Loading the models ...")
def load():
    return {k: ort.InferenceSession(str(ROOT / f"models/{f}.onnx"), providers=["CPUExecutionProvider"])
            for k, f in (("classify", "classify_resnet50"), ("detect", "detect_yolo11s"), ("segment", "segment_deeplabv3plus"))}


st.title("Damage in a photo")
st.write("The app looks for three types of damage in reinforced concrete: **crack**, **concrete loss** (spalling or crushing) "
         "and **rebar damage** (exposed or corroded bars).")
left, right = st.columns([1, 2.4], gap="large")
examples = {p.stem.replace("_", " "): p for p in sorted((ROOT / "examples").glob("*.jpg"))}
with left:
    upload = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"])
    pick = st.radio("Or use an example", list(examples), disabled=upload is not None)
    limit = st.slider("Confidence limit of the boxes", 0.05, 0.80, 0.25, 0.05, help="A low limit finds more damage but gives more false alarms")
try:
    photo = np.array(ImageOps.exif_transpose(Image.open(upload if upload is not None else examples[pick])).convert("RGB"))
except Exception:
    st.error("This file could not be read as a photo. Please use a JPG or PNG file.")
    st.stop()
if max(photo.shape[:2]) > 1600:
    k = 1600 / max(photo.shape[:2])
    photo = cv2.resize(photo, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)

models, small = load(), prepare(photo)
with st.spinner("Looking for damage ..."):
    p, found, mask = classify(models["classify"], small), boxes(models["detect"], small, limit), damaged_area(models["segment"], small)
with left:
    st.image(photo, caption="Photo", width="stretch")
with right:
    share = [100 * float((mask == c).mean()) for c in (1, 2, 3)]
    a, b, c = st.columns([1.5, 1, 1.4])
    a.metric("Main damage", NAMES[int(p.argmax())].capitalize())
    b.metric("Boxes found", len(found))
    c.metric("Damaged share of the photo", f"{sum(share):.1f}%")
    a, b = st.columns(2)
    a.image(draw_boxes(photo, found), caption="Detection: type and position", width="stretch")
    b.image(overlay(photo, mask), caption="Segmentation: damaged area", width="stretch")
    st.markdown(" &nbsp; ".join(f"<span style='color:rgb{COLORS[i]}'>■</span> {NAMES[i].capitalize()}: {share[i]:.1f}%" for i in range(3)), unsafe_allow_html=True)
    st.write("Score of the main damage: " + ", ".join(f"{NAMES[i]} {100 * p[i]:.0f}%" for i in range(3)) + ".")
    st.info("All training photos show damage, so the first model always names a damage type, also for sound concrete. "
            "The three models work separately, so they can disagree. The share is a part of the photo and not a real area in square metres.")
