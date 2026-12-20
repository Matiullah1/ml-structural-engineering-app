from pathlib import Path

import streamlit as st

import ui

ui.title("Machine Learning for Structural Engineering",
         "Change a concrete mix, a beam or a column and see what a trained model predicts. Or let three models look for damage in a photo.")
draw = {"strength": ui.draw_cube, "beam": lambda: ui.draw_beam(300, 450, 1.2, 2.4, (5, 20, 440, 180)),
        "column": lambda: ui.draw_column(False, 400, 400, 1500, 150, 2, (40, 10, 260, 280)),
        "damage": lambda: ui.thumb(Path(__file__).resolve().parents[1] / "examples/Rebar_damage.jpg")}
items = [("strength", "Concrete strength", "How strong is this mix after 3, 28 or 90 days?", "Open concrete"),
         ("beam", "Beam shear strength", "How much shear can a beam without stirrups carry?", "Open beam"),
         ("column", "Column failure mode", "Will the column fail in flexure or in shear?", "Open column"),
         ("damage", "Damage in a photo", "Where are the cracks, concrete loss and rebar damage?", "Open damage photo")]
for k in (0, 2):
    for place, (page, name, text, link) in zip(st.columns(2), items[k:k + 2]):
        with place, ui.card(page):
            words, drawing = st.columns([1.15, 1], vertical_alignment="center")
            with words:
                st.subheader(name, anchor=False)
                ui.html(f"<div class='lab'>{text}</div>")
                if st.button(link, key=f"open_{page}", type="primary"):
                    st.switch_page(f"views/{page}.py")
            with drawing:
                draw[page]()
with ui.card("quality"):
    st.subheader("How good are the models?", anchor=False)
    ui.table(["Task", "Model", "Result on the test set"], [
        ["Compressive strength of concrete", "Gradient boosting", "R² = 0.93"],
        ["Shear strength of beams without stirrups", "Gaussian process", "R² = 0.93"],
        ["Failure mode of columns", "Gradient boosting", "Accuracy = 0.87"],
        ["Main damage in a photo", "ResNet50", "Accuracy = 0.87"],
        ["Damage boxes", "YOLO11s", "mAP50 = 0.67"],
        ["Damaged area", "DeepLabV3+", "Mean IoU = 0.61"]])
    ui.html("<div class='note'>Made in the UREP project <i>Machine Learning for Structural Engineering: A Hands-on Approach for "
            "Undergraduate Students</i>. The final report explains how the models were trained and tested.</div>")
