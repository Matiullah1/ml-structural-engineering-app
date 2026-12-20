import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import predict
import ui
from mechanics import aci_shear

NAMES = ["Width b", "Effective depth d", "Concrete strength fc", "Steel yield strength fy", "Steel ratio", "Aggregate size", "Shear span ratio a/d"]
case = lambda *q: {f"b_{n}": float(x) for n, x in zip(NAMES, q)}
ui.title("Beam shear strength", "A beam without stirrups can fail suddenly along a diagonal crack. Compare the model with the equation of ACI 318-19.")
ui.examples({"Normal beam": case(300, 450, 30, 420, 1.2, 20, 3), "Small laboratory beam": case(150, 250, 35, 420, 2, 10, 3),
             "Very deep beam": case(300, 1200, 30, 420, .8, 20, 3), "High-strength concrete": case(300, 450, 80, 500, 1.8, 15, 3)})

left, right = st.columns([1, 1.5], gap="medium")
with left, ui.card("in"):
    st.subheader("Size and load", anchor=False)
    a, b = st.columns(2)
    q = {"Width b": ui.number(a, "Width b (mm)", "b_Width b", 50., 3000., 10.),
         "Effective depth d": ui.number(b, "Depth d (mm)", "b_Effective depth d", 60., 3000., 10., help="Effective depth, from the top to the steel bars"),
         "Shear span ratio a/d": ui.number(a, "Ratio a/d", "b_Shear span ratio a/d", 1., 9., .1, help="Distance from the load to the support, divided by d")}
    st.subheader("Concrete and steel", anchor=False)
    a, b = st.columns(2)
    q |= {"Concrete strength fc": ui.number(a, "Concrete fc (MPa)", "b_Concrete strength fc", 10., 140., 1.),
          "Aggregate size": ui.number(b, "Aggregate (mm)", "b_Aggregate size", 5., 60., 1., help="Largest aggregate size"),
          "Steel ratio": ui.number(a, "Steel ratio (%)", "b_Steel ratio", .1, 7., .1),
          "Steel yield strength fy": ui.number(b, "Steel fy (MPa)", "b_Steel yield strength fy", 200., 1800., 10.)}

ds = np.linspace(100, 1500, 40)
y, lo, hi = predict.beam([q] + [{**q, "Effective depth d": s} for s in ds])
eq = lambda d: aci_shear(q["Width b"], d, q["Concrete strength fc"], q["Steel ratio"])
aci = eq(q["Effective depth d"])
with right:
    with ui.card("out"):
        ui.values(ui.value("Shear strength, ML model", f"{y[0]:.0f}", "kN"), ui.value("ACI 318-19 equation", f"{aci:.0f}", "kN", ui.EQ, True))
        ui.scale(y[0], lo[0], hi[0], 1.15 * max(hi[0], aci), "kN", aci, "ACI 318-19")
        ui.html("<div class='note'>The model gives a mean strength, so about half of real beams are weaker. The likely range covers 90%. "
                "The ACI value has no strength reduction factor.</div>")
        ui.outside(predict.load()[1]["beam"], q)
    with ui.card("draw"):
        ui.draw_beam(q["Width b"], q["Effective depth d"], q["Steel ratio"], q["Shear span ratio a/d"])
    with ui.card("plot"):
        st.subheader("Size effect: deep beams carry less stress", anchor=False)
        k, names = 1000 / (q["Width b"] * ds), ["ML model with 90% range", "ACI 318-19"]
        t = pd.DataFrame({"d": ds, names[0]: y[1:] * k, names[1]: [eq(s) for s in ds] * k, "lo": lo[1:] * k, "hi": hi[1:] * k})
        x = alt.X("d:Q", title="Effective depth d (mm)", scale=alt.Scale(domain=[0, 1500]))
        band = alt.Chart(t).mark_area(color=ui.ML, opacity=.14).encode(x, alt.Y("lo:Q", title="Shear stress V / (b d) (MPa)"), alt.Y2("hi:Q"))
        line = alt.Chart(t.melt("d", names, "Method", "Stress")).mark_line(strokeWidth=2.5).encode(
            x, alt.Y("Stress:Q"), alt.Color("Method:N", scale=alt.Scale(domain=names, range=[ui.ML, ui.EQ])),
            tooltip=["Method:N", alt.Tooltip("d:Q", title="d (mm)", format=".0f"), alt.Tooltip("Stress:Q", title="Stress (MPa)", format=".2f")])
        c = band + line
        if q["Effective depth d"] <= 1500:
            c += alt.Chart(pd.DataFrame({"d": [q["Effective depth d"]]})).mark_rule(color=ui.INK, strokeDash=[4, 4]).encode(x)
        ui.chart(c)
        if q["Effective depth d"] <= 1500:
            ui.html("<div class='note'>The dashed line is the selected depth.</div>")
