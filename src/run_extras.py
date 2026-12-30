"""Produce the extra artefacts: SHAP plots, segment assignments, retention actions and revenue at risk.

Run after `python -m src.train`:
    python -m src.run_extras
"""

import json

import numpy as np
import pandas as pd

from src.config import DATA, DATA_PATH, MODEL_DIR, REPORT_DIR, SPLIT
from src.explain import category_columns, global_importance, plain_language_drivers, save_global_plots, save_waterfall, shap_values
from src.features import add_features
from src.predict import load_bundle
from src.preprocessing import clean, normalise_inputs, split_data
from src.retention import recommend_actions, revenue_at_risk
from src.segmentation import assign_segments, fit_segments, name_segments


def main():
    REPORT_DIR.mkdir(exist_ok=True)
    bundle = load_bundle()
    raw = pd.read_csv(DATA_PATH)
    cleaned, _ = clean(raw, DATA)
    train, val, test = split_data(cleaned, DATA.target, SPLIT)
    X = cleaned.drop(columns=DATA.target)

    # SHAP on a fixed 1,000-customer sample of the test split (keeps plots readable and runtime short).
    sample = test.drop(columns=DATA.target).sample(n=min(1000, len(test)), random_state=42)
    values, base, names, method, Xe = shap_values(bundle, sample)
    print("SHAP method:", method)
    imp = global_importance(values, names)
    imp.to_csv(REPORT_DIR / "shap_global_importance.csv", index=False)
    save_global_plots(values, Xe, names, REPORT_DIR)

    # Individual explanation: the highest-risk customer in the sample.
    feats = add_features(sample).reset_index(drop=True)
    probs = bundle["calibrated"].predict_proba(sample)[:, 1]
    top = int(np.argmax(probs))
    save_waterfall(values[top], base, Xe[top], names, REPORT_DIR / "shap_waterfall_example.png")
    drivers = plain_language_drivers(values[top], names, feats.iloc[top], category_columns(bundle))
    example = {"customer_index": top, "probability": float(probs[top]), "drivers": drivers}
    (REPORT_DIR / "shap_example_customer.json").write_text(json.dumps(example, indent=2))

    # Segmentation: fit on the training split, apply to everyone.
    scaler, km, sil, k = fit_segments(cleaned, train.index)
    ids = assign_segments(cleaned, scaler, km)
    names_map = name_segments(cleaned, ids)
    scored = pd.read_csv(REPORT_DIR / "scored_customers.csv")
    scored["segment"] = [names_map[c] for c in ids]
    scored["expected_monthly_loss"] = scored["MonthlyCharges"] * scored["churn_probability"]
    scored["recommended_actions"] = [
        " | ".join(recommend_actions(t, s, ten, c, m)) for t, s, ten, c, m in
        zip(scored["risk_tier"], scored["segment"], scored["tenure"], scored["Contract"], scored["MonthlyCharges"])
    ]
    scored.to_csv(REPORT_DIR / "scored_customers.csv", index=False)

    summary = {
        "segmentation": {"k": k, "silhouette": sil, "segments": {str(c): n for c, n in names_map.items()},
                         "sizes": pd.Series([names_map[c] for c in ids]).value_counts().to_dict()},
        "revenue_at_risk_monthly": revenue_at_risk(scored["churn_probability"], scored["MonthlyCharges"]),
        "total_monthly_revenue": float(scored["MonthlyCharges"].sum()),
        "shap_method": method,
    }
    (REPORT_DIR / "extras_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
