"""SHAP explanations for the churn model.

Explains the uncalibrated base pipeline's classifier, in its own output space (log-odds for trees and
logistic regression). Calibration is a monotone map, so the ranking of drivers is the same; the
probabilities quoted to the user come from the calibrated model.

Explainer choice:
    LogisticRegression      -> shap.LinearExplainer (exact, uses a background sample)
    DecisionTree / RF / XGB -> shap.TreeExplainer  (exact, tree-path algorithm)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression


def encode(bundle: dict, X_raw: pd.DataFrame) -> np.ndarray:
    base = bundle["base_pipeline"]
    return base[:-1].transform(X_raw)  # everything except the classifier


def feature_names(bundle: dict) -> list[str]:
    return list(bundle["base_pipeline"].named_steps["preprocess"].get_feature_names_out())


def category_columns(bundle: dict) -> list[str]:
    """Categorical columns the encoder actually one-hot encodes, including engineered ones such as tenure_group."""
    cat = bundle["base_pipeline"].named_steps["preprocess"].named_transformers_["cat"]
    return [str(c) for c in cat.named_steps["impute"].feature_names_in_]


def build_explainer(bundle: dict, background: np.ndarray):
    """Return (explainer, method_name). State the method in any report that shows SHAP values."""
    model = bundle["base_pipeline"].named_steps["model"]
    if isinstance(model, LogisticRegression):
        masker = shap.maskers.Independent(background, max_samples=min(100, len(background)))
        return shap.LinearExplainer(model, masker), "LinearExplainer"
    return shap.TreeExplainer(model), "TreeExplainer"


def shap_values(bundle: dict, X_raw: pd.DataFrame, background: np.ndarray | None = None):
    """SHAP values for the positive (churn) class. Returns (values, base_value, names, method)."""
    Xe = encode(bundle, X_raw)
    if background is None:
        background = Xe
    explainer, method = build_explainer(bundle, background)
    sv = explainer(Xe) if method == "LinearExplainer" else explainer(Xe, check_additivity=False)
    values = np.asarray(sv.values)
    if values.ndim == 3:  # some tree outputs are (rows, features, classes): keep the churn class
        values = values[:, :, 1]
    base = np.asarray(sv.base_values)
    base = float(base[0]) if base.ndim else float(base)
    return values, base, feature_names(bundle), method, Xe


def global_importance(values: np.ndarray, names: list[str]) -> pd.DataFrame:
    """Mean absolute SHAP per feature, largest first."""
    imp = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(values).mean(axis=0)})
    return imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


# Readable wording for engineered flags: (text when 1, text when 0).
FLAG_PHRASES = {
    "is_month_to_month": ("being on a month-to-month contract", "not being on a month-to-month contract"),
    "is_long_contract": ("being on a one- or two-year contract", "not being on a long contract"),
    "is_autopay": ("paying by automatic payment", "not paying by automatic payment"),
    "has_internet": ("having an internet service", "having no internet service"),
}
NUMERIC_PHRASES = {
    "tenure": "a tenure of {v:.0f} months",
    "MonthlyCharges": "a monthly charge of ${v:,.2f}",
    "TotalCharges": "total charges of ${v:,.2f}",
    "avg_monthly_spend": "average monthly spend of ${v:,.2f}",
    "n_services": "{v:.0f} add-on services",
}


def _plain_feature(name: str, feat_row: pd.Series, raw_cols: list[str]) -> str:
    """Turn an encoded feature name into words a customer can follow. feat_row is the engineered row."""
    if name in FLAG_PHRASES:
        on, off = FLAG_PHRASES[name]
        return on if feat_row.get(name, 0) == 1 else off
    if name in NUMERIC_PHRASES and name in feat_row.index and pd.notna(feat_row[name]):
        return NUMERIC_PHRASES[name].format(v=float(feat_row[name]))
    # One-hot columns are named "<column>_<category>". Match the longest known column prefix.
    matches = [c for c in raw_cols if name.startswith(c + "_")]
    if matches:
        col = max(matches, key=len)
        return f"{col.replace('_', ' ')} of '{name[len(col) + 1:]}'"
    return name.replace("_", " ")


def plain_language_drivers(values_row: np.ndarray, names: list[str], feat_row: pd.Series,
                           raw_cols: list[str], top_n: int = 3) -> dict:
    """Sentences for the factors pushing churn risk up and down, for one customer.

    feat_row: the engineered (add_features) row for that customer, so flags and numbers read correctly.
    """
    order = np.argsort(values_row)
    down = [i for i in order if values_row[i] < 0][:top_n]     # most negative first
    up = [i for i in order[::-1] if values_row[i] > 0][:top_n]  # most positive first

    def sentence(i, direction):
        what = _plain_feature(names[i], feat_row, raw_cols)
        verb = "raises" if direction == "up" else "lowers"
        return f"{what[0].upper() + what[1:]} {verb} the churn risk."

    return {
        "increase_churn": [sentence(i, "up") for i in up],
        "decrease_churn": [sentence(i, "down") for i in down],
    }


def save_global_plots(values, Xe, names, out_dir, prefix="shap"):
    """Mean |SHAP| bar chart and beeswarm plot. Returns the two file paths."""
    import matplotlib.pyplot as plt

    imp = global_importance(values, names).head(20)[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(imp["feature"], imp["mean_abs_shap"], color="#2b6cb0")
    ax.set_xlabel("mean |SHAP value| (log-odds)")
    ax.set_title("Top 20 drivers of churn, average impact")
    fig.tight_layout()
    bar_path = out_dir / f"{prefix}_importance_bar.png"
    fig.savefig(bar_path, dpi=130)
    plt.close(fig)

    plt.figure(figsize=(8, 6))
    shap.summary_plot(values, Xe, feature_names=names, max_display=20, show=False)
    plt.title("SHAP beeswarm: direction and spread of each driver")
    plt.tight_layout()
    bee_path = out_dir / f"{prefix}_beeswarm.png"
    plt.savefig(bee_path, dpi=130, bbox_inches="tight")
    plt.close()
    return bar_path, bee_path


def save_waterfall(values_row, base, Xe_row, names, out_path, max_display=12):
    import matplotlib.pyplot as plt

    exp = shap.Explanation(values=values_row, base_values=base, data=Xe_row, feature_names=names)
    plt.figure(figsize=(8, 6))
    shap.plots.waterfall(exp, max_display=max_display, show=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close()
    return out_path
