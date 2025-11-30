# app.py
# electricitybillpredictor — ultra-simple India-friendly UI

import streamlit as st
import numpy as np
import joblib

st.set_page_config(
    page_title="electricitybillpredictor",
    page_icon="⚡",
    layout="centered",
)

st.title("⚡ Electricity Bill Predictor")
st.caption("Enter simple house details and get an easy estimate.")
st.divider()

# ----------------------
# Load model
# ----------------------
@st.cache_resource(show_spinner=False)
def load_model(path="energy_model_cooling.joblib"):
    obj = joblib.load(path)
    if isinstance(obj, dict):
        return obj.get("model"), obj.get("scaler"), obj
    return obj, None, {}

try:
    model, scaler, meta = load_model()
except Exception as e:
    model, scaler, meta = None, None, {}
    st.error(f"Could not load model file. {e}")

# Metrics (optional)
r2_val = meta.get("r2", None)
mae_val = meta.get("mae", None)

# ----------------------
# Very simple inputs (only 5 features)
# ----------------------

st.subheader("House Details")

# 1) House Shape (Compactness)
house_shape = st.slider(
    "House Shape Simplicity (0–1)",
    min_value=0.00, max_value=1.00, value=0.60, step=0.01,
    help="0 = odd shape, 1 = simple square shape"
)

# 2) Outer area
outer_area = st.number_input(
    "Outer Area of House (sq m)",
    min_value=10.0, value=500.0, step=10.0
)

# 3) Total wall size
wall_size = st.number_input(
    "Total Wall Size (sq m)",
    min_value=10.0, value=300.0, step=10.0
)

# 4) Roof Area
roof_area = st.number_input(
    "Roof Area (sq m)",
    min_value=0.0, value=200.0, step=10.0
)

# 5) Building Height
building_height = st.number_input(
    "Building Height (m)",
    min_value=2.0, value=3.5, step=0.1
)

# Removed features → model still needs 8 inputs → fill with ZERO
facing_direction_code = 0
glass_area = 0
glass_layout_code = 0

st.write("")
predict = st.button("Predict Bill Estimate", use_container_width=True)

st.divider()
st.subheader("Result")

if predict:
    if model is None:
        st.error("Model not found. Please keep 'energy_model_cooling.joblib' in the folder.")
    else:
        X = np.array([[
            house_shape,
            outer_area,
            wall_size,
            roof_area,
            building_height,
            facing_direction_code,   # removed feature (fixed as 0)
            glass_area,              # removed feature (fixed as 0)
            glass_layout_code        # removed feature (fixed as 0)
        ]], dtype=float)

        Xs = scaler.transform(X) if scaler is not None else X

        try:
            y = float(model.predict(Xs)[0])
            st.success(f"Estimated Units: **{y:.2f}**")
            st.progress(min(max(y / 60.0, 0), 1.0))
            st.caption("Bar is just a simple visual scale.")
        except Exception as e:
            st.error(f"Prediction failed: {e}")

with st.expander("Model Info"):
    if r2_val is not None:
        st.write(f"R²: **{r2_val:.3f}**")
    if mae_val is not None:
        st.write(f"MAE: **{mae_val:.2f}**")
