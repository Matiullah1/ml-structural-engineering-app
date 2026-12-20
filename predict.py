"""Loads the trained models of the first application and makes the predictions."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent


@st.cache_resource(show_spinner="Loading the models ...")
def load():
    return joblib.load(ROOT / "models/strength_models.joblib"), json.loads((ROOT / "models/inputs.json").read_text())


def concrete(rows):
    """Compressive strength of mixes (MPa) and the table of inputs."""
    t = pd.DataFrame(rows)
    t["Binder"] = t["Cement"] + t["Slag"] + t["Fly ash"]
    t["Water/binder"], t["Log age"] = t["Water"] / t["Binder"], np.log(t["Age"])
    models, info = load()
    return models["concrete"].predict(t[info["concrete"]["X"]]), t


def beam(rows):
    """Predicted shear strength (kN) with a 90% range from the Gaussian process."""
    models, info = load()
    m, x = models["beam"], pd.DataFrame(rows)[info["beam"]["X"]]
    z, s = m.regressor_[-1].predict(m.regressor_[:-1].transform(x), return_std=True)
    back = lambda q: m.transformer_.inverse_transform(np.asarray(q).reshape(-1, 1)).ravel()
    return back(z), back(z - 1.645 * s), back(z + 1.645 * s)


def column(row):
    """Scores of flexure, flexure-shear and shear failure."""
    models, info = load()
    return models["column"].predict_proba(pd.DataFrame([row])[info["column"]["X"]])[0]
