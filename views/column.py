import numpy as np
import streamlit as st

import predict
import ui
from mechanics import column_ratio

NAMES = ["D", "B", "L", "P", "fc", "rho", "fy", "fyt", "db", "s"]
case = lambda shape, *q: {"k_shape": shape, "k_legs": 2, **{f"k_{n}": float(x) for n, x in zip(NAMES, q)}}
ui.title("Column failure mode", "In an earthquake, a column should bend before it fails in shear. The model predicts which failure comes first.")
ui.examples({"Slender column": case("Rectangular", 400, 400, 1600, 800, 30, 2, 420, 420, 10, 100),
             "Short, few hoops": case("Rectangular", 450, 450, 700, 900, 25, 2.5, 400, 350, 6, 300),
             "Bridge pier": case("Circular", 600, 600, 2400, 1000, 35, 2, 450, 420, 10, 80)})

left, right = st.columns([1, 1.5], gap="medium")
with left, ui.card("in"):
    st.subheader("Size and load", anchor=False)
    circular = st.radio("Section", ["Rectangular", "Circular"], key="k_shape", horizontal=True) == "Circular"
    a, b = st.columns(2)
    D = ui.number(a, "Diameter (mm)" if circular else "Depth (mm)", "k_D", 80., 1600., 10., help="In the direction of the horizontal load")
    B = D if circular else ui.number(b, "Width (mm)", "k_B", 80., 1600., 10.)
    L = ui.number(b if circular else a, "Length L (mm)", "k_L", 80., 10000., 50., help="Distance from the base to the point of zero moment")
    P = ui.number(a if circular else b, "Axial load P (kN)", "k_P", -700., 10000., 50., help="Compression is positive")
    st.subheader("Concrete and main bars", anchor=False)
    a, b = st.columns(2)
    fc = ui.number(a, "Concrete fc (MPa)", "k_fc", 15., 120., 1.)
    rho = ui.number(b, "Steel ratio (%)", "k_rho", .5, 6.5, .1)
    fy = ui.number(a, "Bar yield (MPa)", "k_fy", 200., 600., 10.)
    st.subheader("Hoops", anchor=False)
    a, b = st.columns(2)
    db = ui.number(a, "Bar size (mm)", "k_db", 3., 25., 1.)
    s = ui.number(b, "Spacing (mm)", "k_s", 10., 1000., 10.)
    fyt = ui.number(a, "Hoop yield (MPa)", "k_fyt", 200., 1450., 10.)
    legs = 2 if circular else b.number_input("Number of legs", 2, 8, step=1, key="k_legs", help="Hoop legs in the direction of the load")

hoop = 100 * legs * np.pi / 4 * db ** 2 / (B * s)
Ag = np.pi / 4 * D ** 2 if circular else B * D
x = {"Circular section": int(circular), "Depth D": D, "Aspect ratio L/D": L / D, "Concrete strength fc": fc, "Axial load ratio": 1000 * P / (Ag * fc),
     "Longitudinal steel ratio": rho, "Bar yield strength": fy, "Hoop ratio": hoop, "Hoop yield strength": fyt, "Hoop spacing s/D": s / D}
modes = ["Flexure", "Flexure-shear", "Shear"]
p = predict.column(x)
r = column_ratio(circular, D, B, L, fc, P, rho, fy, hoop, fyt)
best, rule = modes[int(p.argmax())], modes[int(np.digitize(r, [.6, 1.]))]
with right:
    with ui.card("out"):
        ui.values(ui.value("Failure mode, ML model", best), ui.value("Simple mechanics check", rule, color=ui.EQ, second=True))
        ui.bars([(n, q, ui.ML if n == best else "#b9c0c7") for n, q in zip(modes, p)])
        ui.html("<div class='note'>The bars show the score of the model for each failure mode.</div>")
        if best != rule:
            st.info("The model and the mechanics check do not agree. A detailed check is needed.")
        ui.outside(predict.load()[1]["column"], x)
    with ui.card("draw"):
        ui.draw_column(circular, D, B, L, s, legs)
    with ui.card("ratios"):
        st.subheader("Calculated from the inputs", anchor=False)
        ui.table(["Value", "Result", "Meaning"], [
            ["Aspect ratio L/D", f"{L / D:.1f}", "Short columns attract more shear"],
            ["Axial load ratio", f"{x['Axial load ratio']:.2f}", "Axial load divided by concrete area and strength"],
            ["Hoop ratio", f"{hoop:.2f}%", "More hoops give more shear strength"],
            ["Shear demand/capacity", f"{r:.2f}", "Below 0.6: flexure. Above 1.0: shear"]])
        ui.html("<div class='note'>In the test set, the model found all 58 flexural failures, 7 of 10 shear failures and 6 of 14 flexure-shear "
                "failures. It is weaker for columns that are different from the laboratory tests.</div>")
