import altair as alt
import pandas as pd
import streamlit as st

import predict
import ui

NAMES = ["Cement", "Water", "Slag", "Fly ash", "Superplasticizer", "Coarse aggregate", "Fine aggregate", "Age"]
mix = lambda *q: {f"c_{n}": float(x) for n, x in zip(NAMES, q)}
ui.title("Concrete strength", "Enter the mass of each component in one cubic metre of concrete, or start from an example.")
ui.examples({"Normal mix": mix(350, 175, 0, 0, 5, 1000, 780, 28), "High strength": mix(480, 150, 0, 0, 12, 950, 800, 56),
             "With fly ash": mix(250, 165, 0, 120, 7, 980, 790, 28), "Too much water": mix(250, 220, 0, 0, 0, 980, 780, 28)})

left, right = st.columns([1, 1.5], gap="medium")
with left, ui.card("in"):
    v = {}
    st.subheader("Binder and water (kg/m³)", anchor=False)
    a, b = st.columns(2)
    for place, n, low, top in ((a, "Cement", 50., 700.), (b, "Water", 50., 300.), (a, "Slag", 0., 400.), (b, "Fly ash", 0., 250.)):
        v[n] = ui.number(place, n, f"c_{n}", low, top, 5.)
    st.subheader("Aggregates and admixture (kg/m³)", anchor=False)
    a, b = st.columns(2)
    for place, n, top, step in ((a, "Coarse aggregate", 1300., 10.), (b, "Fine aggregate", 1100., 10.), (a, "Superplasticizer", 40., 1.)):
        v[n] = ui.number(place, n, f"c_{n}", 0., top, step)
    v["Age"] = ui.number(b, "Age (days)", "c_Age", 1., 365., 1.)

ages = [3, 7, 14, 28, 56, 90]
y, t = predict.concrete([v] + [{**v, "Age": float(q)} for q in ages])
with right:
    with ui.card("out"):
        ui.values(ui.value("Compressive strength", f"{y[0]:.1f}", "MPa"),
                  ui.value("Water/binder ratio", f"{t['Water/binder'][0]:.2f}", color=ui.INK, second=True))
        ui.scale(y[0], max(y[0] - 6.5, 0), y[0] + 6.5, 90, "MPa")
        ui.html("<div class='note'>In the test set, 90% of the errors were below 6.5 MPa.</div>")
        ui.outside(predict.load()[1]["concrete"], t.iloc[0].to_dict())
    with ui.card("mix"):
        st.subheader("What is in the mix (kg/m³)", anchor=False)
        ui.draw_mix(v)
    with ui.card("plot"):
        st.subheader("Strength at other ages", anchor=False)
        x = alt.X("Age:Q", title="Age (days)", axis=alt.Axis(values=ages), scale=alt.Scale(domain=[0, 92], nice=False))
        yy = alt.Y("Strength:Q", title="Predicted strength (MPa)", scale=alt.Scale(domainMin=0))
        tip = [alt.Tooltip("Age:Q", title="Age (days)"), alt.Tooltip("Strength:Q", title="Strength (MPa)", format=".1f")]
        base = alt.Chart(pd.DataFrame({"Age": ages, "Strength": y[1:]})).encode(x, yy, tooltip=tip)
        c = base.mark_line(color=ui.ML, strokeWidth=2.5) + base.mark_circle(color=ui.ML, size=60, opacity=1)
        if v["Age"] <= 90:
            c += alt.Chart(pd.DataFrame({"Age": [v["Age"]], "Strength": [y[0]]})).mark_point(
                size=230, color=ui.INK, strokeWidth=2.5, opacity=1).encode(x, yy, tooltip=tip)
        ui.chart(c)
        if v["Age"] <= 90:
            ui.html("<div class='note'>The black ring is the selected age.</div>")
