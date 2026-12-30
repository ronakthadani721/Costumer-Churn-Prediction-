"""Churn prediction dashboard. Run from the project root:  streamlit run app/app.py"""

import plotly.express as px
import streamlit as st

from common import PALETTE, TIER_COLORS, TIER_ORDER, apply_dark_chart, page_header, scored, style
from src.features import add_features

st.set_page_config(page_title="Churn prediction", page_icon=None, layout="wide")
style()

df = scored()
churn_rate = df["Churn"].mean()
critical = int((df["risk_tier"] == "Critical").sum())
rev_at_risk = float((df["MonthlyCharges"] * df["churn_probability"]).sum())
mrr = float(df["MonthlyCharges"].sum())

page_header("Customer Intelligence Dashboard", "Monitor customer behavior, predict churn risk, and optimize retention strategies.")

st.markdown('<div class="hero-panel"><div class="hero-title">Portfolio health at a glance</div><div class="hero-subtitle">Live insights from the calibrated customer churn model</div></div>', unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f'<div class="kpi-card kpi-indigo"><div class="kpi-label">Total customers</div><div class="kpi-value">{len(df):,}</div><div class="kpi-detail">Customer portfolio</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="kpi-card kpi-rose"><div class="kpi-label">Actual churn</div><div class="kpi-value">{churn_rate:.1%}</div><div class="kpi-detail">Observed churn rate</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="kpi-card kpi-cyan"><div class="kpi-label">Revenue at risk / month</div><div class="kpi-value>${rev_at_risk:,.0f}</div><div class="kpi-detail">{rev_at_risk / mrr:.1%} of monthly revenue</div></div>', unsafe_allow_html=True)
with c4:
    st.markdown(f'<div class="kpi-card kpi-amber"><div class="kpi-label">Critical-risk customers</div><div class="kpi-value">{critical:,}</div><div class="kpi-detail">Requires immediate attention</div></div>', unsafe_allow_html=True)

st.divider()
left, right = st.columns(2)

with left:
    by_contract = df.groupby("Contract")["Churn"].mean().reset_index()
    fig = px.bar(by_contract, x="Contract", y="Churn", text=by_contract["Churn"].map("{:.1%}".format),
                 title="Churn rate by contract", color_discrete_sequence=[PALETTE["churn"]])
    fig.update_layout(yaxis_tickformat=".0%", yaxis_title="churn rate", xaxis_title=None, height=360, margin=dict(t=50),
                      paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                      title=dict(font=dict(color="#172033")),
                      font=dict(color="#172033"),
                      xaxis=dict(tickfont=dict(color="#475569"), title_font=dict(color="#475569")),
                      yaxis=dict(tickfont=dict(color="#475569"), title_font=dict(color="#475569")))
    fig.update_traces(textposition="outside")
    fig = apply_dark_chart(fig)
    st.plotly_chart(fig, width="stretch")

with right:
    order = ["0-1 yr", "1-2 yr", "2-4 yr", "4-6 yr", "6+ yr"]
    df["tenure_group"] = add_features(df)["tenure_group"].astype(str)
    by_tenure = df.groupby("tenure_group")["Churn"].mean().reindex(order).reset_index()
    fig = px.bar(by_tenure, x="tenure_group", y="Churn", text=by_tenure["Churn"].map("{:.1%}".format),
                 title="Churn rate by tenure", color_discrete_sequence=[PALETTE["keep"]])
    fig.update_layout(yaxis_tickformat=".0%", yaxis_title="churn rate", xaxis_title=None, height=360, margin=dict(t=50),
                      paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                      title=dict(font=dict(color="#172033")),
                      font=dict(color="#172033"),
                      xaxis=dict(tickfont=dict(color="#475569"), title_font=dict(color="#475569")),
                      yaxis=dict(tickfont=dict(color="#475569"), title_font=dict(color="#475569")))
    fig.update_traces(textposition="outside")
    fig = apply_dark_chart(fig)
    st.plotly_chart(fig, width="stretch")

st.subheader("Risk tier distribution")
tiers = df["risk_tier"].value_counts().reindex(TIER_ORDER).reset_index()
tiers.columns = ["risk_tier", "customers"]
fig = px.bar(tiers, x="risk_tier", y="customers", color="risk_tier", color_discrete_map=TIER_COLORS, text="customers")
fig.update_layout(showlegend=False, height=300, xaxis_title=None, yaxis_title="customers", margin=dict(t=20),
                  paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", font=dict(color="#172033"),
                  xaxis=dict(tickfont=dict(color="#475569")), yaxis=dict(tickfont=dict(color="#475569")))
fig = apply_dark_chart(fig)
st.plotly_chart(fig, width="stretch")
st.markdown(
    '<p class="note">Revenue at risk = sum of monthly charges × calibrated churn probability, over all scored customers. '
    "Churn rate uses the actual labels. Pages in the sidebar cover prediction, segments, performance, explanations and batch scoring.</p>",
    unsafe_allow_html=True,
)
