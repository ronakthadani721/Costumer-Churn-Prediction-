"""Global SHAP views and a per-customer explanation for high-risk customers."""

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import shap
import streamlit as st

from common import REPORT_DIR, apply_dark_chart, bundle, page_header, scored, shap_importance, style
from src.explain import category_columns, plain_language_drivers, shap_values
from src.features import add_features

st.set_page_config(page_title="Explainability", layout="wide")
style()
page_header("Explainable AI", "Understand global churn drivers and explain individual customer decisions.")

st.subheader("Global feature importance")
imp = shap_importance().head(20)
fig = px.bar(imp.iloc[::-1], x="mean_abs_shap", y="feature", orientation="h", title="Mean |SHAP| (top 20)",
             color_discrete_sequence=["#2b6cb0"])
fig.update_layout(height=520, yaxis_title=None, xaxis_title="mean |SHAP| (log-odds)")
fig = apply_dark_chart(fig)
st.plotly_chart(fig, width="stretch")

left, right = st.columns(2)
with left:
    st.image(str(REPORT_DIR / "shap_importance_bar.png"), caption="Mean |SHAP| bar chart (saved)")
with right:
    st.image(str(REPORT_DIR / "shap_beeswarm.png"), caption="Beeswarm: direction and spread per driver (saved)")

st.subheader("Explain one high-risk customer")
df = scored().sort_values("churn_probability", ascending=False).head(200).reset_index(drop=True)
features = bundle()["feature_columns"]
pick = st.selectbox(
    "Customer (top 200 by churn probability)",
    range(len(df)),
    format_func=lambda i: f"{df.loc[i, 'churn_probability']:.1%} · {df.loc[i, 'Contract']} · tenure {int(df.loc[i, 'tenure'])} mo · {df.loc[i, 'segment']}",
)
row = df.loc[[pick], features]
values, base, names, method, Xe = shap_values(bundle(), row)
feat_row = add_features(row).iloc[0]
drivers = plain_language_drivers(values[0], names, feat_row, category_columns(bundle()))

c1, c2 = st.columns([3, 2])
with c1:
    exp = shap.Explanation(values=values[0], base_values=base, data=Xe[0], feature_names=names)
    plt.figure(figsize=(8, 5.4))
    shap.plots.waterfall(exp, max_display=12, show=False)
    st.pyplot(plt.gcf(), clear_figure=True)
with c2:
    st.markdown(f"**Explainer:** `{method}`")
    st.markdown("**Increases churn probability**")
    for s in drivers["increase_churn"]:
        st.markdown(f"- {s}")
    st.markdown("**Decreases churn probability**")
    for s in drivers["decrease_churn"]:
        st.markdown(f"- {s}")
