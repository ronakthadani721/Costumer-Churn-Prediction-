"""Upload a CSV, score every row, and download it with probabilities and risk tiers added."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import TIER_ORDER, bundle, page_header, style
from src.predict import predict_frame

st.set_page_config(page_title="Batch scoring", layout="wide")
style()
page_header("Batch Scoring", "Upload customer records, generate predictions, and export decision-ready results.")
b = bundle()
required = b["feature_columns"]
st.caption(f"Upload a CSV with these columns (an ID column and a Churn column are optional and kept as-is): {', '.join(required)}")

up = st.file_uploader("CSV file", type=["csv"])
if up is None:
    st.info("Upload a CSV to score it. Every row is kept, so the output lines up with the input.")
    st.stop()

try:
    data = pd.read_csv(up)
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not read the file: {exc}")
    st.stop()

missing = [c for c in required if c not in data.columns]
if missing:
    st.error("Missing required column(s): " + ", ".join(missing))
    st.stop()

with st.spinner("Scoring..."):
    out = predict_frame(data, b)

st.success(f"Scored {len(out):,} rows.")
c1, c2, c3 = st.columns(3)
c1.metric("Mean churn probability", f"{out['churn_probability'].mean():.1%}")
c2.metric("Flagged to contact", f"{int(out['churn_label'].sum()):,}")
c3.metric("Critical-risk rows", f"{int((out['risk_tier'] == 'Critical').sum()):,}")

counts = out["risk_tier"].value_counts().reindex(TIER_ORDER).fillna(0).astype(int)
fig = go.Figure(go.Bar(x=counts.index.astype(str), y=counts.values,
                       marker_color=["#2f855a", "#b7791f", "#dd6b20", "#c0392b"],
                       text=counts.values, textposition="outside"))
fig.update_layout(title="Risk tier distribution", height=300, margin=dict(t=50, b=30),
                  paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", font=dict(color="#172033"),
                  xaxis=dict(tickfont=dict(color="#475569")),
                  yaxis=dict(tickfont=dict(color="#475569"), title="Customers"))

st.plotly_chart(fig, width="stretch")

st.dataframe(out.head(100), width="stretch", hide_index=True)
st.download_button(
    "Download scored CSV",
    data=out.to_csv(index=False).encode("utf-8"),
    file_name="scored_customers_output.csv",
    mime="text/csv",
    type="primary",
)
