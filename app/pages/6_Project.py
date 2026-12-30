"""Project page: objective, business problem, algorithms, architecture, data, training and stack."""

import streamlit as st

from common import metadata, page_header, style

st.set_page_config(page_title="Project", layout="wide")
style()
meta = metadata()
t = meta["test_metrics"]

page_header("About ChurnIQ", "Architecture, modeling approach, and system technology.")

st.header("Project objective")
st.write(
    "Identify subscribers likely to cancel, explain why, and recommend a retention action, so that the "
    "retention team spends its budget on the customers worth saving."
)

st.header("Business problem")
st.write(
    "Churn removes recurring revenue. A missed churner costs the revenue a successful retention would have kept, "
    "while a retention offer costs money even when it is not needed. The model's job is to rank customers by "
    "calibrated probability and to set a threshold where the expected gain from an offer is positive."
)

st.header("Machine learning algorithms")
st.markdown(
    """
- **Logistic regression** (class-weighted): transparent baseline, and the selected model. Explained exactly with `LinearExplainer`.
- **Decision tree**: single-tree baseline with tuned depth and leaf size.
- **Random forest**: bagged trees, `TreeExplainer`.
- **XGBoost**: gradient-boosted trees with `scale_pos_weight`, `TreeExplainer`.
- **KMeans**: customer segmentation on usage and spend, fitted on the training split.
- **Sigmoid calibration**: maps scores to probabilities that match observed churn rates.
"""
)

st.header("System architecture")
st.html(
    """
<svg viewBox="0 0 920 150" xmlns="http://www.w3.org/2000/svg" style="width:100%;max-width:920px;font-family:sans-serif">
  <defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#4a5568"/></marker></defs>
  <g font-size="13" text-anchor="middle">
    <rect x="10"  y="40" width="150" height="70" rx="8" fill="#ebf4ff" stroke="#2b6cb0"/><text x="85" y="70" font-weight="600">Raw CSV</text><text x="85" y="90" font-size="11">data/ · any target</text>
    <rect x="195" y="40" width="165" height="70" rx="8" fill="#ebf4ff" stroke="#2b6cb0"/><text x="277" y="70" font-weight="600">Preprocessing</text><text x="277" y="90" font-size="11">clean · features · impute · encode</text>
    <rect x="395" y="40" width="165" height="70" rx="8" fill="#ebf4ff" stroke="#2b6cb0"/><text x="477" y="70" font-weight="600">Model</text><text x="477" y="90" font-size="11">tuned · calibrated · threshold</text>
    <rect x="595" y="40" width="130" height="70" rx="8" fill="#fff5f0" stroke="#c0392b"/><text x="660" y="70" font-weight="600">SHAP</text><text x="660" y="90" font-size="11">global · per customer</text>
    <rect x="760" y="40" width="150" height="70" rx="8" fill="#f0fff4" stroke="#2f855a"/><text x="835" y="70" font-weight="600">Dashboard</text><text x="835" y="90" font-size="11">Streamlit app</text>
  </g>
  <g stroke="#4a5568" stroke-width="1.6" marker-end="url(#a)">
    <line x1="162" y1="75" x2="193" y2="75"/><line x1="362" y1="75" x2="393" y2="75"/>
    <line x1="562" y1="75" x2="593" y2="75"/><line x1="727" y1="75" x2="758" y2="75"/>
  </g>
</svg>"""
)
st.caption("Data → preprocessing → model → SHAP → dashboard. Preprocessing and the model are one saved joblib pipeline.")

st.header("Model training workflow")
st.markdown(
    """
1. Clean the raw file: blank text to missing, `TotalCharges` to numeric, drop the ID, remove duplicates, map the target.
2. Split stratified into train, validation and test.
3. Fit four default models with class weights on the training split.
4. Tune each with `RandomizedSearchCV` (25 iterations, stratified 5-fold CV, scoring PR-AUC) on the training split.
5. Select the best tuned model on validation PR-AUC.
6. Calibrate on validation (sigmoid).
7. Choose the threshold on validation by expected net value.
8. Evaluate once on test. Save with joblib, write metadata JSON, reload and check predictions match exactly.
"""
)
st.markdown(
    f"**Final test results:** PR-AUC {t['pr_auc']:.3f}, ROC-AUC {t['roc_auc']:.3f}, recall {t['recall']:.1%}, "
    f"precision {t['precision']:.1%} at threshold {meta['threshold']:.2f}."
)

st.header("Technology stack")
st.markdown(
    """
- **Language and data:** Python, pandas, NumPy
- **Modelling:** scikit-learn (Pipeline, ColumnTransformer, calibration), XGBoost
- **Explainability:** SHAP (TreeExplainer, LinearExplainer)
- **Tuning:** scikit-learn RandomizedSearchCV
- **Persistence:** joblib, JSON metadata
- **Notebooks:** Jupyter (nbformat, nbconvert)
- **Dashboard:** Streamlit, Plotly, Matplotlib
- **Testing:** pytest
"""
)
