"""Customer segmentation: KMeans on usage and spend, with plain-language cluster names.

Fitted on the training split only, then applied to everyone. Segmentation is unsupervised, so it never
sees the churn label, but fitting on the training rows keeps the same discipline as the model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import N_SEGMENTS, RANDOM_STATE
from src.features import add_features

SEG_FEATURES = [
    "tenure", "MonthlyCharges", "avg_monthly_spend", "n_services",
    "is_month_to_month", "is_long_contract", "has_internet",
]


def segment_matrix(df: pd.DataFrame) -> pd.DataFrame:
    feats = add_features(df)
    return feats[SEG_FEATURES].astype(float)


def fit_segments(df: pd.DataFrame, fit_index, k: int = N_SEGMENTS):
    """Fit scaler and KMeans on the rows in fit_index. Returns (scaler, kmeans, silhouette, k)."""
    X = segment_matrix(df)
    Xs = StandardScaler().fit(X.loc[fit_index])
    Z = Xs.transform(X.loc[fit_index])
    km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(Z)
    sil = float(silhouette_score(Z, km.labels_, sample_size=min(2000, len(Z)), random_state=RANDOM_STATE))
    return Xs, km, sil, k


def assign_segments(df: pd.DataFrame, scaler, kmeans) -> np.ndarray:
    X = segment_matrix(df)
    return kmeans.predict(scaler.transform(X))


def name_segments(df: pd.DataFrame, cluster_ids: np.ndarray) -> dict:
    """Give each cluster a plain-language name from its average profile in original units.

    Rules are checked in priority order, and each name is used at most once. Anything left over gets
    a descriptive fallback, so a name never repeats.
    """
    prof = segment_matrix(df).assign(cluster=cluster_ids).groupby("cluster").mean()
    median_charge = float(segment_matrix(df)["MonthlyCharges"].median())

    def rules(row):
        return [
            ("price-sensitive month-to-month",
             row["is_month_to_month"] >= 0.6 and row["MonthlyCharges"] < median_charge),
            ("high-value loyal",
             row["tenure"] >= 36 and row["MonthlyCharges"] >= median_charge and row["is_month_to_month"] < 0.6),
            ("new customers, early tenure",
             row["tenure"] <= 12),
            ("premium month-to-month",
             row["is_month_to_month"] >= 0.6 and row["MonthlyCharges"] >= median_charge),
            ("established, lower spend",
             row["tenure"] >= 24 and row["MonthlyCharges"] < median_charge),
        ]

    names: dict[int, str] = {}
    used: set[str] = set()
    # Assign the most specific matches first (clusters that satisfy the most rules).
    order = sorted(prof.index, key=lambda c: -sum(ok for _, ok in rules(prof.loc[c])))
    for c in order:
        for label, ok in rules(prof.loc[c]):
            if ok and label not in used:
                names[c] = label
                used.add(label)
                break
        else:
            names[c] = f"mid-tenure steady spend (cluster {c})"
    return names


def segment_table(df: pd.DataFrame, cluster_ids: np.ndarray, names: dict) -> pd.DataFrame:
    labelled = df.assign(segment=[names[c] for c in cluster_ids])
    return labelled
