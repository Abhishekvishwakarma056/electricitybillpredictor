# app.py
# electricitybillpredictor — minimal, fresh UI

import streamlit as st
import numpy as np
import joblib
import pandas as pd
from typing import Tuple, Optional

# -----------------------------
# Page setup & light theming
# -----------------------------
st.set_page_config(
    page_title="electricitybillpredictor",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
:root { --brand:#2f68ff; }
.stApp {
  font-family: Inter, -apple-system, Segoe UI, Roboto, Arial, sans-serif;
}
h1,h2,h3 { letter-spacing:0.2px; }
.kpi {
  padding: 18px 20px; border-radius: 14px; border: 1px solid #eee;
  background: linear-gradient(180deg, #ffffff, #fafcff);
}
.kpi .value { font-size: 42px; font-weight: 800; line-height: 1.0; }
.kpi .label { color: #6b7280; font-size: 13px; margin-top: 6px; }
.primary-btn button {
  width: 100%; height: 46px; font-weight: 700;
  border-radius: 12px; border: 1px solid #1f4fe6 !important;
  background: var(--brand) !important; color: #fff !important;
}
.small { color:#6b7280; font-size: 12px; }
.section-title { font-size:15px; font-weight:700; color:#111827; margin-bottom:6px; }
hr { border: none; border-top:1px solid #eee; margin: 8px 0 16px; }
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Header
# -----------------------------
c1, c2 = st.columns([4, 1])
with c1:
    st.markdown("## ⚡ electricitybillpredictor")
    st.caption("Quick estimate of household cooling/electricity use — simple inputs, one click.")
with c2:
    st.write("")  # spacer

st.write("")

# -----------------------------
# Model loader
# -----------------------------
@st.cache_resource(show_spinner=False)
def load_model(path: str = "energy_model_cooling.joblib") -> Tuple[object, Optional[object], dict]:
    obj = joblib.load(path)
    if isinstance(obj, dict):
        return obj.get("model"), obj.get("scaler"), {
            "r2": obj.get("r2"),
            "mae": obj.get("mae"),
            "feature_names": obj.get("feature_names"),
        }
    return obj, None, {}

try:
    model, scaler, meta = load_model()
except Exception as e:
    model, scaler, meta = None, None, {}
    st.error(f"Failed to load model file. {e}")

# Metrics (optional display only)
r2_val = meta.get("r2")
mae_val = meta.get("mae")

# -----------------------------
# Sidebar — Inputs (renamed)
# -----------------------------
with st.sidebar:
    st.markdown("### Inputs")
    st.caption("Use typical/defaults if unsure. Units in **sq.m** / **m**.")

    # Renamed fields (mapped later)
    # (1) Envelope Efficiency -> building compactness
    envelope_efficiency = st.slider(
        "Envelope Efficiency (0—1)",
        min_value=0.00, max_value=1.00, value=0.62, step=0.01,
        help="Higher = better external shell efficiency (similar to compactness)."
    )

    # (2) Shell Area -> total surface area
    shell_area = st.number_input(
        "Shell Area, outer (sq.m)", min_value=10.0, value=500.0, step=10.0,
        help="Total outer surface area of the building."
    )

    # (3) Opaque Area -> total wall area
    opaque_wall_area = st.number_input(
        "Opaque Wall Area (sq.m)", min_value=10.0, value=300.0, step=10.0,
        help="Total exterior wall area (without windows/doors)."
    )

    # (4) Roof Footprint -> roof area
    roof_footprint = st.number_input(
        "Roof Footprint (sq.m)", min_value=0.0, value=200.0, step=10.0,
        help="Approximate roof area."
    )

    # (5) Floor-to-Ceiling Height -> building height
    floor_to_ceiling = st.number_input(
        "Floor-to-Ceiling Height (m)", min_value=2.0, value=3.5, step=0.1,
        help="Typical: 3.0–3.5 m for single storey."
    )

    # (7) Glazing Area -> window glass area
    glazing_area = st.number_input(
        "Glazing Area (sq.m)", min_value=0.0, value=10.0, step=1.0,
        help="Total area of windows/glass."
    )

    with st.expander("Advanced orientation & glass layout", expanded=False):
        # (6) Orientation Code -> facing_direction numeric
        orientation_label = st.selectbox(
            "Orientation",
            options=[("North", 2), ("East", 3), ("South", 4), ("West", 5)],
            format_func=lambda x: x[0],
            help="Used internally as a numeric code for the model."
        )
        # (8) Glass Layout Code -> glass distribution numeric
        glass_layout = st.selectbox(
            "Glass Layout",
            options=[
                ("Even distribution", 0),
                ("Front-heavy", 1),
                ("Back-heavy", 2),
                ("Left-side biased", 3),
                ("Right-side biased", 4),
                ("Concentrated bay", 5),
            ],
            format_func=lambda x: x[0],
            help="Used internally as a numeric code."
        )

    st.write("")
    run = st.container()
    with run:
        st.markdown("<div class='primary-btn'>", unsafe_allow_html=True)
        predict = st.button("Predict", type="primary", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    st.caption("We only keep values in your browser session; nothing is uploaded.")

# -----------------------------
# Main — Results panel
# -----------------------------
left, right = st.columns([1.2, 1])
with left:
    st.markdown("#### Result")
    st.write("<hr/>", unsafe_allow_html=True)

    if predict:
        if model is None:
            st.error("Model not available. Add **energy_model_cooling.joblib** to the app folder.")
        else:
            # Map renamed UI -> model features (order preserved)
            fd_num = orientation_label[1] if isinstance(orientation_label, tuple) else 2
            gd_num = glass_layout[1] if isinstance(glass_layout, tuple) else 0

            X = np.array([[
                envelope_efficiency,     # compactness
                shell_area,              # total surface area
                opaque_wall_area,        # total wall area
                roof_footprint,          # roof area
                floor_to_ceiling,        # building height
                fd_num,                  # facing direction code
                glazing_area,            # window glass area
                gd_num                   # glass area distribution code
            ]], dtype=float)

            Xs = scaler.transform(X) if scaler is not None else X
            try:
                y = float(model.predict(Xs)[0])
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                y = None

            if y is not None:
                kpi = st.container()
                with kpi:
                    st.markdown("<div class='kpi'>", unsafe_allow_html=True)
                    st.markdown(f"<div class='value'>{y:.2f}</div>", unsafe_allow_html=True)
                    st.markdown("<div class='label'>Estimated energy / bill units</div>", unsafe_allow_html=True)
                    st.markdown("</div>", unsafe_allow_html=True)

                # Simple gauge bar
                st.progress(min(max(y / 60.0, 0), 1.0))
                st.caption("Progress bar is a rough visual scale (0–60 range, adjustable).")

                # Optional: top features if available
                with st.expander("Why this estimate? (feature influence)", expanded=False):
                    if hasattr(model, "feature_importances_"):
                        names = [
                            "Envelope efficiency",
                            "Shell area",
                            "Opaque wall area",
                            "Roof footprint",
                            "Floor-to-ceiling height",
                            "Orientation code",
                            "Glazing area",
                            "Glass layout code",
                        ]
                        fi = model.feature_importances_
                        fi_df = pd.DataFrame({"feature": names, "importance": fi}).sort_values(
                            "importance", ascending=False
                        )
                        st.bar_chart(fi_df.set_index("feature"))
                        st.write("Most influential (top 3):")
                        for _, row in fi_df.head(3).iterrows():
                            st.write(f"- **{row['feature']}** ({row['importance']:.3f})")
                    else:
                        st.write("Model doesn't expose feature importances.")

with right:
    st.markdown("#### Model info")
    st.write("<hr/>", unsafe_allow_html=True)
    if r2_val is not None:
        st.metric("R² (validation)", f"{r2_val:.3f}")
    if mae_val is not None:
        st.metric("MAE (validation)", f"{mae_val:.2f}")
    st.write("")
    st.markdown(
        """
        <div class='small'>
        This is a simplified estimator for quick what-if checks.  
        Results vary with actual appliance mix, insulation, and climate.
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("---")
st.caption("© electricitybillpredictor — lightweight demo UI")
