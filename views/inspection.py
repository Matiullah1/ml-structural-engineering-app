from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image, ImageOps

import ui
from vision import COLORS, NAMES, boxes, classify, damaged_area, draw_boxes, overlay, prepare

ROOT = Path(__file__).resolve().parents[1]


@st.cache_resource(show_spinner="Loading the models ...")
def load():
    return {k: ort.InferenceSession(str(ROOT / f"models/{f}.onnx"), providers=["CPUExecutionProvider"])
            for k, f in (("classify", "classify_resnet50"), ("detect", "detect_yolo11s"), ("segment", "segment_deeplabv3plus"))}


@st.cache_data(show_spinner="Inspecting the photo ...", max_entries=20)
def look(small, limit):
    m = load()
    return classify(m["classify"], small), boxes(m["detect"], small, limit), damaged_area(m["segment"], small)


ui.title("Concrete inspection", "Upload a photo of a concrete structure. Three models inspect it: one names the main damage, one draws boxes, and one marks the damaged area.")
examples = {p.stem.replace("_", " "): p for p in sorted((ROOT / "examples").glob("*.jpg"))}
with ui.card("in"):
    a, b = st.columns([1.2, 1], gap="large")
    upload = a.file_uploader("Upload a photo of damaged concrete", type=["jpg", "jpeg", "png"])
    pick = b.radio("Or use an example", list(examples), horizontal=True, disabled=upload is not None)
    limit = b.slider("Confidence limit of the boxes", .05, .80, .25, .05, help="A low limit finds more damage but gives more false alarms")
try:
    photo = np.array(ImageOps.exif_transpose(Image.open(upload if upload is not None else examples[pick])).convert("RGB"))
except Exception:
    st.error("This file could not be read as a photo. Please use a JPG or PNG file.")
    st.stop()
if max(photo.shape[:2]) > 1600:
    k = 1600 / max(photo.shape[:2])
    photo = cv2.resize(photo, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)

p, found, mask = look(prepare(photo), limit)
share = [100 * float((mask == c).mean()) for c in (1, 2, 3)]
left, right = st.columns([1, 1.5], gap="medium")
with left, ui.card("out"):
    ui.values(ui.value("Main damage", NAMES[int(p.argmax())].capitalize()))
    ui.html(f"<div class='note'>{len(found)} box{'' if len(found) == 1 else 'es'} found. "
            f"{sum(share):.1f}% of the photo is marked as damaged.</div>")
with right, ui.card("types"):
    ui.table(["Damage type", "Score", "Boxes", "Share of the photo"], [
        [f"<i style='background:rgb{COLORS[i]}'></i>{NAMES[i].capitalize()}", f"{100 * p[i]:.0f}%", sum(f[0] == i for f in found), f"{share[i]:.1f}%"]
        for i in range(3)], right=(1, 2, 3))
with ui.card("photos"):
    for place, image, text in zip(st.columns(3), (photo, draw_boxes(photo, found), overlay(photo, mask)),
                                  ("Photo", "Boxes: type and position", "Damaged area")):
        with place:
            ui.picture(image, text)
st.info("All training photos show damage, so the first model always names a damage type, also for sound concrete. "
        "The three models work separately, so they can disagree. The share is a part of the photo and not a real area in square metres.")
