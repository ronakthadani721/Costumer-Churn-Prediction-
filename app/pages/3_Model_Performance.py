"""Metrics, curves, confusion matrix, threshold analysis and model comparison. Test-split numbers."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from common import apply_dark_chart, calibration, metadata, model_comparison, page_header, style, test_scores, threshold_sweep, tuning_summary

st.set_page_config(page_title="Model performance", layout="wide")
style()
page_header("Model Performance", "Monitor discrimination, calibration, threshold trade-offs, and test-holdout results.")
meta = metadata()
t = meta["test_metrics"]
thr = meta["threshold"]
ts = test_scores()
prevalence = float(ts["y"].mean())

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("PR-AUC", f"{t['pr_auc']:.3f}", f"no-skill {prevalence:.3f}", delta_color="off")
m2.metric("ROC-AUC", f"{t['roc_auc']:.3f}")
m3.metric("Recall", f"{t['recall']:.1%}")
m4.metric("Precision", f"{t['precision']:.1%}")
m5.metric("F1", f"{t['f1']:.3f}")


left, right = st.columns(2)
with left:
    fpr, tpr, _ = roc_curve(ts["y"], ts["p"])
    fig = go.Figure()
    fig.add_scatter(x=fpr, y=tpr, mode="lines", name=f"ROC-AUC {t['roc_auc']:.3f}", line=dict(color="#2b6cb0"))
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="chance", line=dict(dash="dash", color="#8a94a6"))
    fig.update_layout(title="ROC curve (test)", xaxis_title="false positive rate", yaxis_title="true positive rate", height=380)
    fig = apply_dark_chart(fig)
    st.plotly_chart(fig, width="stretch")
with right:
    p, r, _ = precision_recall_curve(ts["y"], ts["p"])
    fig = go.Figure()
    fig.add_scatter(x=r, y=p, mode="lines", name=f"PR-AUC {t['pr_auc']:.3f}", line=dict(color="#c0392b"))
    fig.add_hline(y=ts["y"].mean(), line=dict(dash="dash", color="#8a94a6"), annotation_text="no-skill")
    fig.update_layout(title="Precision-recall curve (test)", xaxis_title="recall", yaxis_title="precision", height=380)
    fig = apply_dark_chart(fig)
    st.plotly_chart(fig, width="stretch")

left, right = st.columns(2)
with left:
    cm = t["confusion_matrix"]
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    fig = go.Figure(go.Heatmap(z=z, x=["Pred: retained", "Pred: churn"], y=["Actual: retained", "Actual: churn"],
                               text=z, texttemplate="%{text}", colorscale="Blues", showscale=False))
    fig.update_layout(title=f"Confusion matrix at threshold {thr:.2f} (test)", height=380, yaxis_autorange="reversed")
    fig = apply_dark_chart(fig)
    st.plotly_chart(fig, width="stretch")
with right:
    sw = threshold_sweep()
    fig = go.Figure()
    fig.add_scatter(x=sw.threshold, y=sw.recall, name="recall", line=dict(color="#2b6cb0"))
    fig.add_scatter(x=sw.threshold, y=sw.precision, name="precision", line=dict(color="#c0392b"))
    fig.add_scatter(x=sw.threshold, y=sw.flagged_rate, name="share contacted", line=dict(color="#8a94a6", dash="dot"))
    fig.add_vline(x=thr, line=dict(color="black", dash="dash"))
    fig.update_layout(title="Threshold analysis (validation)", xaxis_title="threshold", yaxis_tickformat=".0%", height=380)
    fig = apply_dark_chart(fig)
    st.plotly_chart(fig, width="stretch")

st.markdown(
    f"At threshold **{thr:.2f}** the model catches **{cm['tp']}** of {cm['tp'] + cm['fn']} churners on test, "
    f"and {cm['fp']} of the {cm['fp'] + cm['tn']} retained customers are contacted by mistake. "
    "Net value is flat between 0.05 and 0.10, so a higher threshold such as 0.20 gives up a little value to contact about half as many customers."
)

st.subheader("Model comparison (validation, tuned)")
cmp = model_comparison()
c1, c2 = st.columns([1, 1])
c1.dataframe(cmp.round(4), width="stretch", hide_index=True)
c2.dataframe(tuning_summary()[["model", "default_cv_pr_auc_mean", "tuned_cv_pr_auc_mean", "gain_over_default"]].round(4),
             width="stretch", hide_index=True)

st.subheader("Calibration (test)")
cal = calibration()
fig = go.Figure()
fig.add_scatter(x=[0, 0.8], y=[0, 0.8], mode="lines", name="perfect", line=dict(dash="dash", color="#8a94a6"))
fig.add_scatter(x=cal.mean_predicted, y=cal.observed_rate, mode="lines+markers", name="model", line=dict(color="#2b6cb0"))
fig.update_layout(xaxis_title="predicted probability", yaxis_title="observed churn rate", height=360,
                  xaxis_range=[0, 0.8], yaxis_range=[0, 0.8])
fig = apply_dark_chart(fig)
st.plotly_chart(fig, width="stretch")
