"""Train, tune, calibrate, select, threshold and save the churn model.

Run from the project root:
    python -m src.train

Steps
1. Clean the raw CSV and split stratified 60 / 20 / 20 (train / validation / test).
2. Fit four models with class weights on the training split (default settings).
3. Tune each model with RandomizedSearchCV: stratified 5-fold CV on the training split, scoring PR-AUC.
4. Pick the best tuned model by validation PR-AUC.
5. Calibrate it (sigmoid) on the validation split, so a 0.7 means about 70%.
6. Choose the decision threshold on the validation split by expected net value.
7. Evaluate once on the test split.
8. Save the pipeline with joblib and write metadata JSON. Reload and check predictions match exactly.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import BUSINESS, DATA, DATA_PATH, MODEL_DIR, RANDOM_STATE, REPORT_DIR, SPLIT
from src.features import add_features
from src.preprocessing import build_preprocessor, clean, split_data
from src.retention import choose_threshold, risk_tier

N_ITER = 25
CV_FOLDS = 5


def make_pipeline(estimator) -> Pipeline:
    """Full pipeline: feature engineering -> preprocessing -> model. Input is a cleaned frame without the target."""
    return Pipeline(
        [
            ("features", FunctionTransformer(add_features)),
            ("preprocess", build_preprocessor()),
            ("model", estimator),
        ]
    )


def candidates(scale_pos_weight: float) -> dict:
    return {
        "LogisticRegression": LogisticRegression(
            class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE
        ),
        "DecisionTree": DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(
            class_weight="balanced", n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            scale_pos_weight=scale_pos_weight, eval_metric="aucpr", random_state=RANDOM_STATE,
            n_jobs=1, tree_method="hist",
        ),
    }


PARAM_SPACE = {
    "LogisticRegression": {"model__C": np.logspace(-3, 2, 30), "model__penalty": ["l2"]},
    "DecisionTree": {
        "model__max_depth": [3, 4, 5, 6, 8, 10, 12, None],
        "model__min_samples_leaf": [5, 10, 20, 40, 80],
        "model__criterion": ["gini", "entropy"],
    },
    "RandomForest": {
        "model__n_estimators": [200, 400, 600],
        "model__max_depth": [4, 6, 8, 12, None],
        "model__min_samples_leaf": [5, 10, 20, 40],
        "model__max_features": ["sqrt", 0.5],
    },
    "XGBoost": {
        "model__n_estimators": [200, 400, 700],
        "model__max_depth": [2, 3, 4, 5, 6],
        "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "model__subsample": [0.7, 0.85, 1.0],
        "model__colsample_bytree": [0.6, 0.8, 1.0],
        "model__min_child_weight": [1, 3, 5, 10],
        "model__reg_lambda": [0.5, 1.0, 5.0],
    },
}


def metrics_at(y_true, prob, threshold: float) -> dict:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, prob),
        "pr_auc": average_precision_score(y_true, prob),
        "brier": brier_score_loss(y_true, prob),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def tune_all(train: pd.DataFrame, target: str):
    X, y = train.drop(columns=target), train[target].to_numpy()
    spw = float((y == 0).sum() / (y == 1).sum())
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    tuned, tuning_log = {}, {}
    for name, est in candidates(spw).items():
        base = make_pipeline(est)
        default_cv = cross_val_score(base, X, y, cv=cv, scoring="average_precision", n_jobs=1)
        search = RandomizedSearchCV(
            base, PARAM_SPACE[name], n_iter=N_ITER, scoring="average_precision", cv=cv,
            random_state=RANDOM_STATE, n_jobs=-1, refit=True,
        )
        search.fit(X, y)
        tuned[name] = search.best_estimator_
        tuning_log[name] = {
            "default_cv_pr_auc_mean": float(default_cv.mean()),
            "tuned_cv_pr_auc_mean": float(search.best_score_),
            "gain_over_default": float(search.best_score_ - default_cv.mean()),
            "best_params": {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
                            for k, v in search.best_params_.items()},
        }
        print(f"{name}: default CV PR-AUC {default_cv.mean():.4f} -> tuned {search.best_score_:.4f}")
    return tuned, tuning_log


def main():
    REPORT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    raw = pd.read_csv(DATA_PATH)
    cleaned, cleaning_log = clean(raw, DATA)
    train, val, test = split_data(cleaned, DATA.target, SPLIT)
    y_tr, y_va, y_te = (d[DATA.target].to_numpy() for d in (train, val, test))
    X_tr, X_va, X_te = (d.drop(columns=DATA.target) for d in (train, val, test))

    tuned, tuning_log = tune_all(train, DATA.target)

    # Validation comparison of tuned models (uncalibrated), for the model-comparison table.
    rows = []
    for name, pipe in tuned.items():
        prob = pipe.predict_proba(X_va)[:, 1]
        rows.append({"model": name, "pr_auc_val": average_precision_score(y_va, prob),
                     "roc_auc_val": roc_auc_score(y_va, prob)})
    comparison = pd.DataFrame(rows).sort_values("pr_auc_val", ascending=False)
    best_name = comparison.iloc[0]["model"]
    base_pipe = tuned[best_name]
    print(f"Selected: {best_name} (validation PR-AUC {comparison.iloc[0]['pr_auc_val']:.4f})")

    # Calibrate on validation (the model never saw it). FrozenEstimator stops refitting the base model.
    calibrated = CalibratedClassifierCV(FrozenEstimator(base_pipe), method="sigmoid")
    calibrated.fit(X_va, y_va)

    p_va = calibrated.predict_proba(X_va)[:, 1]
    p_te = calibrated.predict_proba(X_te)[:, 1]

    # Decision threshold by expected net value on validation.
    threshold, sweep = choose_threshold(p_va, X_va["MonthlyCharges"], y_va, BUSINESS)
    print(f"Threshold chosen on validation: {threshold:.2f}")

    test_metrics = metrics_at(y_te, p_te, threshold)
    test_metrics["roc_auc"] = roc_auc_score(y_te, p_te)
    test_metrics["pr_auc"] = average_precision_score(y_te, p_te)
    test_metrics["brier"] = brier_score_loss(y_te, p_te)
    test_metrics["net_value_test"] = float(
        ((p_te >= threshold) * (p_te * BUSINESS.save_rate * BUSINESS.lifetime_months * X_te["MonthlyCharges"].to_numpy()
                                - BUSINESS.offer_cost)).sum()
    )
    # Baseline: always predict the majority class, to show what accuracy alone hides.
    baseline_acc = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr).score(X_te, y_te)
    test_metrics["baseline_majority_accuracy"] = float(baseline_acc)

    # Calibration check: predicted probability vs observed rate on test.
    frac_pos, mean_pred = calibration_curve(y_te, p_te, n_bins=10, strategy="quantile")
    calib_df = pd.DataFrame({"mean_predicted": mean_pred, "observed_rate": frac_pos})
    calib_df.to_csv(REPORT_DIR / "calibration_test.csv", index=False)

    # Reload check: saved model must give identical output.
    bundle = {"calibrated": calibrated, "base_pipeline": base_pipe, "model_name": best_name,
              "threshold": threshold, "feature_columns": list(X_tr.columns)}
    path = MODEL_DIR / "churn_pipeline.joblib"
    joblib.dump(bundle, path)
    reloaded = joblib.load(path)
    p_reloaded = reloaded["calibrated"].predict_proba(X_te)[:, 1]
    identical = bool(np.array_equal(p_te, p_reloaded))
    if not identical:
        raise RuntimeError("Reloaded model predictions differ from the trained model.")

    encoded = base_pipe.named_steps["preprocess"].get_feature_names_out().tolist()
    metadata = {
        "version": "1.0.0",
        "model_name": best_name,
        "training_date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "random_state": RANDOM_STATE,
        "data_source": str(DATA_PATH.name),
        "target": DATA.target,
        "positive_label": DATA.positive_label,
        "rows_after_cleaning": int(len(cleaned)),
        "split": {"train": len(train), "validation": len(val), "test": len(test),
                  "test_size": SPLIT.test_size, "val_size": SPLIT.val_size},
        "input_features": list(X_tr.columns),
        "encoded_features": encoded,
        "threshold": threshold,
        "threshold_basis": "maximises total expected net value on validation",
        "business_assumptions": BUSINESS.__dict__,
        "calibration": "sigmoid, fitted on validation split",
        "test_metrics": test_metrics,
        "model_comparison_validation": comparison.to_dict(orient="records"),
        "tuning": tuning_log,
        "reload_check_identical": identical,
        "cleaning_log": cleaning_log,
    }
    (MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2, default=float))

    comparison.to_csv(REPORT_DIR / "model_comparison_validation.csv", index=False)
    sweep.to_csv(REPORT_DIR / "threshold_analysis.csv", index=False)
    pd.DataFrame(
        [{"model": k, **{kk: vv for kk, vv in v.items() if kk != "best_params"}} for k, v in tuning_log.items()]
    ).to_csv(REPORT_DIR / "tuning_summary.csv", index=False)

    # Scored population for the dashboard: calibrated probability and risk tier for every customer.
    scored = cleaned.copy()
    scored["churn_probability"] = calibrated.predict_proba(cleaned.drop(columns=DATA.target))[:, 1]
    scored["risk_tier"] = risk_tier(scored["churn_probability"])
    scored["split"] = np.select(
        [scored.index.isin(train.index), scored.index.isin(val.index)], ["train", "validation"], "test"
    )
    scored.to_csv(REPORT_DIR / "scored_customers.csv", index=False)

    print("Test metrics:", {k: round(v, 4) for k, v in test_metrics.items() if isinstance(v, float)})
    print("Saved:", path)


if __name__ == "__main__":
    main()
