"""Scoring: a single customer dict or a whole DataFrame, using the saved calibrated pipeline."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Mapping

import joblib
import pandas as pd

from src.config import DATA, MODEL_DIR
from src.preprocessing import normalise_inputs
from src.retention import risk_tier


@lru_cache(maxsize=1)
def load_bundle() -> dict:
    return joblib.load(MODEL_DIR / "churn_pipeline.joblib")


@lru_cache(maxsize=1)
def load_metadata() -> dict:
    return json.loads((MODEL_DIR / "model_metadata.json").read_text())


def predict_frame(df: pd.DataFrame, bundle: dict | None = None) -> pd.DataFrame:
    """Score many customers. Returns the input rows plus churn_probability, churn_label and risk_tier."""
    bundle = bundle or load_bundle()
    required = bundle["feature_columns"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"missing required input column(s): {', '.join(missing)}")
    X = normalise_inputs(df[required], DATA)
    prob = bundle["calibrated"].predict_proba(X)[:, 1]
    out = df.copy().reset_index(drop=True)
    out["churn_probability"] = prob
    out["churn_label"] = (prob >= bundle["threshold"]).astype(int)
    out["risk_tier"] = risk_tier(prob)
    return out


def predict_churn(customer: Mapping, bundle: dict | None = None) -> dict:
    """Score one customer given as a dict of raw Telco-style fields.

    Returns {"probability": 0-1 calibrated, "label": 0 or 1, "risk_tier": str, "threshold": float}.
    """
    bundle = bundle or load_bundle()
    row = predict_frame(pd.DataFrame([dict(customer)]), bundle).iloc[0]
    return {
        "probability": float(row["churn_probability"]),
        "label": int(row["churn_label"]),
        "risk_tier": str(row["risk_tier"]),
        "threshold": float(bundle["threshold"]),
    }
