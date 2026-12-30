"""Risk groups and customer segments, with filters."""

import plotly.express as px
import streamlit as st

from common import TIER_COLORS, TIER_ORDER, apply_dark_chart, page_header, scored, style

st.set_page_config(page_title="Segmentation", layout="wide")
style()
page_header("Risk Segmentation", "Explore customer clusters and prioritize retention exposure.")

df = scored()
with st.sidebar:
    st.header("Filters")
    tiers = st.multiselect("Risk tier", TIER_ORDER, default=TIER_ORDER)
    segs = st.multiselect("Segment", sorted(df["segment"].unique()), default=sorted(df["segment"].unique()))
    contracts = st.multiselect("Contract", sorted(df["Contract"].unique()), default=sorted(df["Contract"].unique()))

f = df[df["risk_tier"].isin(tiers) & df["segment"].isin(segs) & df["Contract"].isin(contracts)]
st.write(f"**{len(f):,}** customers match the filters.")

if f.empty:
    st.warning("No customers match these filters.")
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Churn rate (actual)", f"{f['Churn'].mean():.1%}")
c2.metric("Revenue at risk / month", f"${(f['MonthlyCharges'] * f['churn_probability']).sum():,.0f}")
c3.metric("Average churn probability", f"{f['churn_probability'].mean():.1%}")

left, right = st.columns(2)
with left:
    by_tier = f.groupby("risk_tier", observed=False).size().reindex(TIER_ORDER).dropna().reset_index(name="customers")
    fig = px.bar(by_tier, x="risk_tier", y="customers", color="risk_tier", color_discrete_map=TIER_COLORS,
                 title="Customers by risk group")
    fig.update_layout(showlegend=False, height=340, xaxis_title=None)
    fig = apply_dark_chart(fig)
    st.plotly_chart(fig, width="stretch")
with right:
    by_seg = f.groupby("segment").agg(customers=("Churn", "size"), churn_rate=("Churn", "mean"),
                                      revenue_at_risk=("expected_monthly_loss", "sum")).reset_index()
    fig = px.bar(by_seg.sort_values("revenue_at_risk"), x="revenue_at_risk", y="segment", orientation="h",
                 title="Expected monthly revenue loss by segment", color_discrete_sequence=["#2b6cb0"],
                 hover_data={"churn_rate": ":.1%", "customers": True})
    fig.update_layout(height=340, yaxis_title=None, xaxis_title="$ per month")
    fig = apply_dark_chart(fig)
    st.plotly_chart(fig, width="stretch")

st.subheader("Risk group by segment (customers)")
heat = f.pivot_table(index="segment", columns="risk_tier", values="customerID" if "customerID" in f else "Churn",
                     aggfunc="size", fill_value=0, observed=False)
heat = heat.reindex(columns=[t for t in TIER_ORDER if t in heat.columns])
fig = px.imshow(heat, text_auto=True, color_continuous_scale="Blues", aspect="auto")
fig.update_layout(height=320, coloraxis_showscale=False, xaxis_title=None, yaxis_title=None)
fig = apply_dark_chart(fig)
st.plotly_chart(fig, width="stretch")

st.subheader("Segment profiles")
prof = f.groupby("segment").agg(customers=("Churn", "size"), median_tenure=("tenure", "median"),
                                median_monthly=("MonthlyCharges", "median"),
                                month_to_month_share=("is_month_to_month", "mean"),
                                actual_churn=("Churn", "mean"), mean_probability=("churn_probability", "mean")).round(3)
st.dataframe(prof, width="stretch")
