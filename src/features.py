"""Row-wise feature engineering. Nothing here looks at the target or at other rows, so it cannot leak.

Each feature is added only when its source columns exist, so the code runs on any CSV that
has some of the Telco columns. Missing source values are left as NaN for the pipeline to impute.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATA, DataConfig

ADDON_SERVICES = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]
TENURE_BINS = [-1, 12, 24, 48, 72, np.inf]
TENURE_LABELS = ["0-1 yr", "1-2 yr", "2-4 yr", "4-6 yr", "6+ yr"]


def add_features(df: pd.DataFrame, cfg: DataConfig = DATA) -> pd.DataFrame:
    out = df.copy()

    # Tenure group: lifecycle stage. Early tenure is where most churn happens.
    if cfg.tenure in out.columns:
        out["tenure_group"] = pd.cut(
            pd.to_numeric(out[cfg.tenure], errors="coerce"),
            bins=TENURE_BINS, labels=TENURE_LABELS,
        ).astype("object")

    # Average monthly spend = lifetime total / months. Tenure 0 has no history,
    # so fall back to the current monthly charge.
    if cfg.total_charges in out.columns and cfg.tenure in out.columns and cfg.monthly_charges in out.columns:
        tenure = pd.to_numeric(out[cfg.tenure], errors="coerce")
        total = pd.to_numeric(out[cfg.total_charges], errors="coerce")
        monthly = pd.to_numeric(out[cfg.monthly_charges], errors="coerce")
        out["avg_monthly_spend"] = np.where(tenure > 0, total / tenure.where(tenure > 0), monthly)

    # Number of add-on services the customer actually has.
    present = [c for c in ADDON_SERVICES if c in out.columns]
    if present:
        out["n_services"] = out[present].apply(lambda s: s.astype("string").eq("Yes")).sum(axis=1).astype(int)

    # Contract flags: month-to-month customers churn most, so make it explicit.
    if "Contract" in out.columns:
        contract = out["Contract"].astype("string")
        out["is_month_to_month"] = contract.eq("Month-to-month").astype(int)
        out["is_long_contract"] = contract.isin(["One year", "Two year"]).astype(int)

    # Automatic payment is a commitment signal.
    if "PaymentMethod" in out.columns:
        out["is_autopay"] = out["PaymentMethod"].astype("string").str.contains("automatic", case=False, na=False).astype(int)

    if "InternetService" in out.columns:
        out["has_internet"] = out["InternetService"].astype("string").ne("No").astype(int)

    return out
