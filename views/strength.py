import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from mechanics import aci_shear, column_ratio

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, RED = "#2a78d6", "#eb6834", "#c8373c"


@st.cache_resource(show_spinner="Loading the models ...")
def load():
    return joblib.load(ROOT / "models/strength_models.joblib"), json.loads((ROOT / "models/inputs.json").read_text())


MODELS, INFO = load()


def outside(kind, values):
    """Warn when an input is outside the laboratory tests that were used for training."""
    limits = INFO[kind]["range"]
    bad = [f"{k}: {v:.3g} (tests: {limits[k][0]:.3g} to {limits[k][2]:.3g})" for k, v in values.items()
           if k in limits and not limits[k][0] - 1e-9 <= v <= limits[k][2] + 1e-9]
    if bad:
        st.warning("These values are outside the laboratory tests, so the prediction is not reliable:\n\n- " + "\n- ".join(bad))


def concrete(v):
    binder = v["Cement"] + v["Slag"] + v["Fly ash"]
    row = {**v, "Water/binder": v["Water"] / binder, "Binder": binder, "Log age": np.log(v["Age"])}
    return float(MODELS["concrete"].predict(pd.DataFrame([row])[INFO["concrete"]["X"]])[0]), row


def beam(rows):
    """Predicted shear strength with a 90% range from the Gaussian process."""
    m, x = MODELS["beam"], pd.DataFrame(rows)[INFO["beam"]["X"]]
    z, s = m.regressor_[-1].predict(m.regressor_[:-1].transform(x), return_std=True)
    back = lambda q: m.transformer_.inverse_transform(np.asarray(q).reshape(-1, 1)).ravel()
    return back(z), back(z - 1.645 * s), back(z + 1.645 * s)


def show(f, ax):
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(f, width="stretch")
    plt.close(f)


st.title("Strength and failure mode")
t1, t2, t3 = st.tabs(["Concrete strength", "Beam shear strength", "Column failure mode"])

with t1:
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.subheader("Concrete mix")
        cols, v = st.columns(2), {}
        for i, (name, start, top, step) in enumerate([
                ("Cement", 350.0, 700.0, 10.0), ("Water", 175.0, 300.0, 5.0), ("Slag", 0.0, 400.0, 10.0), ("Fly ash", 0.0, 250.0, 10.0),
                ("Superplasticizer", 5.0, 40.0, 1.0), ("Coarse aggregate", 1000.0, 1300.0, 10.0), ("Fine aggregate", 780.0, 1100.0, 10.0)]):
            v[name] = cols[i % 2].number_input(f"{name} (kg/m³)", 50.0 if name in ("Cement", "Water") else 0.0, top, start, step)
        v["Age"] = cols[1].number_input("Age (days)", 1, 365, 28)
    with right:
        y, row = concrete(v)
        a, b = st.columns(2)
        a.metric("Predicted compressive strength", f"{y:.1f} MPa")
        b.metric("Water/binder ratio", f"{row['Water/binder']:.2f}")
        st.write(f"Likely range: **{max(y - 6.5, 0):.0f} to {y + 6.5:.0f} MPa**. In the test set, 90% of the errors were below 6.5 MPa.")
        outside("concrete", row)
        ages = [3, 7, 14, 28, 56, 90]
        f, ax = plt.subplots(figsize=(6.4, 3.3))
        ax.plot(ages, [concrete({**v, "Age": q})[0] for q in ages], marker="o", color=BLUE, label="Same mix at other ages")
        if v["Age"] <= 90:
            ax.scatter([v["Age"]], [y], color=ORANGE, zorder=3, s=60, label="Selected age")
        ax.set(xlabel="Age (days)", ylabel="Predicted strength (MPa)", ylim=(0, None))
        ax.legend(frameon=False, loc="lower right")
        ax.grid(alpha=.3)
        show(f, ax)

with t2:
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.subheader("Beam without stirrups")
        c1, c2 = st.columns(2)
        q = {"Width b": c1.number_input("Width b (mm)", 50.0, 3000.0, 300.0, 10.0),
             "Effective depth d": c2.number_input("Effective depth d (mm)", 60.0, 3000.0, 450.0, 10.0),
             "Concrete strength fc": c1.number_input("Concrete strength fc (MPa)", 10.0, 140.0, 30.0, 1.0),
             "Steel yield strength fy": c2.number_input("Steel yield strength fy (MPa)", 200.0, 1800.0, 420.0, 10.0),
             "Steel ratio": c1.number_input("Steel ratio (%)", 0.1, 7.0, 1.2, 0.1),
             "Aggregate size": c2.number_input("Aggregate size (mm)", 5.0, 60.0, 20.0, 1.0),
             "Shear span ratio a/d": c1.number_input("Shear span ratio a/d", 1.0, 9.0, 3.0, 0.1)}
    with right:
        y, lo, hi = (w[0] for w in beam([q]))
        aci = aci_shear(q["Width b"], q["Effective depth d"], q["Concrete strength fc"], q["Steel ratio"])
        a, b = st.columns(2)
        a.metric("Predicted shear strength (ML)", f"{y:.0f} kN")
        b.metric("ACI 318-19 equation", f"{aci:.0f} kN")
        st.write(f"Likely range of the ML model (90%): **{lo:.0f} to {hi:.0f} kN**. The ML value is a mean strength, so about half of "
                 "real beams are weaker. The ACI value is shown without the strength reduction factor.")
        outside("beam", q)
        ds = np.linspace(100, 1500, 40)
        m, low, high = beam([{**q, "Effective depth d": s} for s in ds])
        k = 1000 / (q["Width b"] * ds)
        f, ax = plt.subplots(figsize=(6.4, 3.3))
        ax.fill_between(ds, low * k, high * k, color=BLUE, alpha=.18, lw=0)
        ax.plot(ds, m * k, color=BLUE, label="ML model with 90% range")
        ax.plot(ds, [aci_shear(q["Width b"], s, q["Concrete strength fc"], q["Steel ratio"]) for s in ds] * k, color=ORANGE, ls="--", label="ACI 318-19")
        ax.set(xlabel="Effective depth d (mm)", ylabel="Shear stress V / (b d) (MPa)", ylim=(0, None), title="Size effect: deep beams carry less stress")
        ax.legend(frameon=False)
        ax.grid(alpha=.3)
        show(f, ax)

with t3:
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.subheader("Column under cyclic load")
        circular = st.radio("Section", ["Rectangular", "Circular"], horizontal=True) == "Circular"
        c1, c2 = st.columns(2)
        D = c1.number_input("Diameter (mm)" if circular else "Depth in load direction (mm)", 80.0, 1600.0, 400.0, 10.0)
        B = D if circular else c2.number_input("Width (mm)", 80.0, 1600.0, 400.0, 10.0)
        L = c1.number_input("Cantilever length (mm)", 80.0, 10000.0, 1600.0, 50.0, help="Distance from the base to the point of zero moment")
        P = c2.number_input("Axial load (kN)", -700.0, 10000.0, 800.0, 50.0, help="Compression is positive")
        fc = c1.number_input("Concrete strength (MPa)", 15.0, 120.0, 30.0, 1.0)
        rho = c2.number_input("Longitudinal steel ratio (%)", 0.5, 6.5, 2.0, 0.1)
        fy = c1.number_input("Bar yield strength (MPa)", 200.0, 600.0, 420.0, 10.0)
        fyt = c2.number_input("Hoop yield strength (MPa)", 200.0, 1450.0, 420.0, 10.0)
        db = c1.number_input("Hoop bar diameter (mm)", 3.0, 25.0, 10.0, 1.0)
        s = c2.number_input("Hoop spacing (mm)", 10.0, 1000.0, 100.0, 10.0)
        legs = 2 if circular else c1.number_input("Hoop legs in load direction", 2, 8, 2)
    with right:
        hoop = 100 * legs * np.pi / 4 * db ** 2 / (B * s)
        Ag = np.pi / 4 * D ** 2 if circular else B * D
        x = {"Circular section": int(circular), "Depth D": D, "Aspect ratio L/D": L / D, "Concrete strength fc": fc, "Axial load ratio": 1000 * P / (Ag * fc),
             "Longitudinal steel ratio": rho, "Bar yield strength": fy, "Hoop ratio": hoop, "Hoop yield strength": fyt, "Hoop spacing s/D": s / D}
        names = ["Flexure", "Flexure-shear", "Shear"]
        p = MODELS["column"].predict_proba(pd.DataFrame([x])[INFO["column"]["X"]])[0]
        r = column_ratio(circular, D, B, L, fc, P, rho, fy, hoop, fyt)
        rule = names[int(np.digitize(r, [.6, 1.]))]
        a, b = st.columns(2)
        a.metric("Predicted failure mode (ML)", names[int(p.argmax())])
        b.metric("Simple mechanics check", rule)
        st.write(f"Aspect ratio L/D = **{L / D:.1f}**, axial load ratio = **{x['Axial load ratio']:.2f}**, hoop ratio = **{hoop:.2f}%**, "
                 f"shear demand/capacity = **{r:.2f}**.")
        f, ax = plt.subplots(figsize=(6.4, 2.1))
        bars = ax.barh(names[::-1], 100 * p[::-1], color=[RED, ORANGE, BLUE])
        ax.bar_label(bars, fmt="%.0f%%", padding=4)
        ax.set(xlabel="Model score (%)", xlim=(0, 115))
        show(f, ax)
        if names[int(p.argmax())] != rule:
            st.info("The ML model and the mechanics check do not agree. A detailed check is needed.")
        outside("column", x)
        st.write("In the test set, the model found all 58 flexural failures, 7 of 10 shear failures and 6 of 14 flexure-shear failures. "
                 "It is weaker for columns that are different from the laboratory tests.")
