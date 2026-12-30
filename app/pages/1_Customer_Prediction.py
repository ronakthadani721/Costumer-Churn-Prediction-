"""Score one customer: probability, risk tier, SHAP explanation and recommended actions."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

from common import TIER_COLORS, apply_dark_chart, bundle, metadata, page_header, raw_inputs, scored, segmenter, style, tier_pill
from src.explain import category_columns, plain_language_drivers, shap_values
from src.features import add_features
from src.predict import predict_churn
from src.retention import recommend_actions
from src.segmentation import assign_segments

st.set_page_config(page_title="Customer prediction", layout="wide")
style()
page_header("Customer Prediction", "Score an individual customer and understand the factors behind the prediction.")

meta = metadata()
feature_cols = meta["input_features"]
df_scored = scored()
raw = raw_inputs()

mode = st.radio("Customer", ["Existing customer", "New customer (enter details)"], horizontal=True)

if mode == "Existing customer":
    labels = [
        f"#{i} · {r.Contract} · tenure {int(r.tenure)} mo · ${r.MonthlyCharges:,.0f}/mo"
        for i, r in df_scored[feature_cols].iterrows()
    ]
    choice = st.selectbox("Select a customer", range(len(labels)), format_func=lambda i: labels[i])
    customer = df_scored.loc[choice, feature_cols].to_dict()
    segment = df_scored.loc[choice, "segment"]
else:
    with st.form("new_customer"):
        st.caption("Enter the account details. Fields match the training data.")
        cols = st.columns(3)
        customer = {}
        for n, col in enumerate(feature_cols):
            target_col = cols[n % 3]
            if col in ("tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"):
                default = float(raw[col].median()) if pd.api.types.is_numeric_dtype(raw[col]) else 0.0
                if col == "SeniorCitizen":
                    customer[col] = int(target_col.selectbox(col, [0, 1], index=0))
                elif col == "TotalCharges":
                    customer[col] = target_col.number_input(col, min_value=0.0, value=default, step=1.0)
                elif col == "tenure":
                    customer[col] = int(target_col.number_input(col, min_value=0, max_value=120, value=12, step=1))
                else:
                    customer[col] = target_col.number_input(col, min_value=0.0, value=default, step=1.0)
            else:
                options = sorted(raw[col].dropna().astype(str).unique().tolist())
                customer[col] = target_col.selectbox(col, options)
        submitted = st.form_submit_button("Score customer", type="primary")
    if not submitted and "new_result" not in st.session_state:
        st.info("Enter details and press Score customer.")
        st.stop()
    if submitted:
        st.session_state["new_result"] = dict(customer)
    customer = st.session_state["new_result"]
    scaler, km, names, _ = segmenter()
    seg_id = assign_segments(pd.DataFrame([customer]), scaler, km)[0]
    segment = names.get(seg_id, "mid-tenure steady spend")

result = predict_churn(customer, bundle())
prob, tier = result["probability"], result["risk_tier"]

left_result, right_result = st.columns([1.15, 2])
with left_result:
    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number={"suffix": "%", "font": {"size": 34, "color": "#F1F5F9"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#94A3B8", "tickfont": {"color": "#94A3B8"}},
            "bar": {"color": TIER_COLORS.get(tier, "#6366F1")},
            "bgcolor": "#1A2438",
            "bordercolor": "#263247",
            "borderwidth": 1,
            "steps": [{"range": [0, 100], "color": "#111827"}],
        },
        title={"text": "Churn probability", "font": {"size": 16, "color": "#CBD5E1"}},
    ))
    gauge = apply_dark_chart(gauge)
    gauge.update_layout(height=280, margin=dict(l=20, r=20, t=60, b=20))
    st.plotly_chart(gauge, width="stretch")
with right_result:
    st.markdown('<div class="kpi-grid" style="grid-template-columns:repeat(3,minmax(0,1fr));margin-top:0">', unsafe_allow_html=True)
    st.markdown(f'<div class="kpi-card kpi-{("rose" if tier in ("High","Critical") else "amber" if tier=="Medium" else "indigo")}"><div class="kpi-label">Risk classification</div><div class="kpi-value" style="font-size:28px">{tier}</div><div class="kpi-detail">Calibrated risk tier</div></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="kpi-card kpi-cyan"><div class="kpi-label">Recommended decision</div><div class="kpi-value" style="font-size:24px">{"Contact" if result["label"] else "No contact"}</div><div class="kpi-detail">Threshold {result["threshold"]:.2f}</div></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="kpi-card kpi-indigo"><div class="kpi-label">Customer segment</div><div class="kpi-value" style="font-size:21px;white-space:normal">{segment}</div><div class="kpi-detail">Behavior cluster</div></div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

st.subheader("Why this score")
inp = pd.DataFrame([customer])[feature_cols]
values, base, names, method, Xe = shap_values(bundle(), inp)
feat_row = add_features(inp).iloc[0]
drivers = plain_language_drivers(values[0], names, feat_row, category_columns(bundle()))

left, right = st.columns([3, 2])
with left:
    exp = shap.Explanation(values=values[0], base_values=base, data=Xe[0], feature_names=names)
    plt.figure(figsize=(8, 5.4), facecolor="#151D2E")
    shap.plots.waterfall(exp, max_display=12, show=False)
    ax = plt.gca()
    ax.set_facecolor("#151D2E")
    ax.tick_params(colors="#CBD5E1")
    plt.title(f"SHAP waterfall ({method}, log-odds)")
    st.pyplot(plt.gcf(), clear_figure=True)
with right:
    st.markdown("**Pushing churn risk up**")
    for s in drivers["increase_churn"]:
        st.markdown(f"- {s}")
    st.markdown("**Pulling churn risk down**")
    for s in drivers["decrease_churn"]:
        st.markdown(f"- {s}")

st.subheader("Recommended retention actions")
actions = recommend_actions(tier, segment, customer.get("tenure"), customer.get("Contract"), customer.get("MonthlyCharges"))
for a in actions:
    st.markdown(f"- {a}")
st.caption("Probabilities are calibrated: 0.70 means about 70 in 100 similar customers churn. "
           "SHAP values explain the uncalibrated model, so they show direction and rank, not exact probability shifts.")
