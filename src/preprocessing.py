"""Cleaning, splitting and the sklearn preprocessing pipeline.

Order matters for leakage:
    clean -> add_features -> stratified split -> fit preprocessor on TRAIN only.
Only `clean` and `add_features` are row-wise and stateless, so they can run on everything.
Anything that learns from data (imputer medians, scaler means, category lists) is fitted inside the
Pipeline, which only sees the training split.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import DATA, SPLIT, DataConfig, SplitConfig


def clean(df: pd.DataFrame, cfg: DataConfig = DATA, require_target: bool = True) -> tuple[pd.DataFrame, list[str]]:
    """Fix types, handle blanks, duplicates and the target. Returns the cleaned frame and a decision log.

    Set require_target=False when scoring new customers, which have no churn label.
    """
    log: list[str] = []
    out = df.copy()

    out.columns = [str(c).strip() for c in out.columns]

    if require_target and cfg.target not in out.columns:
        raise KeyError(f"target column '{cfg.target}' not found")

    # 1. Blank strings are missing values, not text.
    obj_cols = out.select_dtypes(include=["object", "string"]).columns
    blanks = 0
    for c in obj_cols:
        s = out[c].astype("string").str.strip()
        blanks += int((s == "").sum())
        out[c] = s.replace("", pd.NA)
    if blanks:
        log.append(f"Replaced {blanks} blank strings with NaN (blank text is missing, not a category).")

    # 2. TotalCharges is text in the raw file. Coerce it to numeric; unparseable values become NaN.
    if cfg.total_charges in out.columns and not pd.api.types.is_numeric_dtype(out[cfg.total_charges]):
        before = out[cfg.total_charges].isna().sum()
        out[cfg.total_charges] = pd.to_numeric(out[cfg.total_charges], errors="coerce")
        new_na = int(out[cfg.total_charges].isna().sum() - before)
        log.append(f"Converted {cfg.total_charges} to numeric. {new_na} unparseable values became NaN.")

    # 3. Duplicates: exact duplicate rows, then repeated identifiers (keep first occurrence).
    n_before = len(out)
    out = out.drop_duplicates()
    if len(out) < n_before:
        log.append(f"Dropped {n_before - len(out)} exact duplicate rows.")
    for c in cfg.id_columns:
        if c in out.columns:
            dup_ids = int(out[c].duplicated().sum())
            if dup_ids:
                out = out.drop_duplicates(subset=[c], keep="first")
                log.append(f"Dropped {dup_ids} rows with a repeated {c}; kept first occurrence.")

    # 4. Identifiers carry no signal and would let the model memorise customers.
    dropped_ids = [c for c in cfg.id_columns if c in out.columns]
    if dropped_ids:
        out = out.drop(columns=dropped_ids)
        log.append(f"Dropped identifier column(s): {', '.join(dropped_ids)}.")

    if cfg.target not in out.columns:
        return out.reset_index(drop=True), log

    # 5. Target to 0/1. Rows with a missing target cannot be used for training.
    missing_target = int(out[cfg.target].isna().sum())
    if missing_target:
        out = out.dropna(subset=[cfg.target])
        log.append(f"Dropped {missing_target} rows with a missing target.")
    out[cfg.target] = (out[cfg.target].astype(str).str.strip() == cfg.positive_label).astype(int)
    log.append(f"Target '{cfg.target}' mapped to 1 where value == '{cfg.positive_label}', else 0.")

    return out.reset_index(drop=True), log


def split_data(df: pd.DataFrame, target: str = DATA.target, cfg: SplitConfig = SPLIT):
    """Stratified train / validation / test split. Returns (train, val, test) frames."""
    train_val, test = train_test_split(
        df, test_size=cfg.test_size, stratify=df[target], random_state=cfg.random_state
    )
    relative_val = cfg.val_size / (1 - cfg.test_size)
    train, val = train_test_split(
        train_val, test_size=relative_val, stratify=train_val[target], random_state=cfg.random_state
    )
    return train, val, test  # original row labels kept, so splits can be mapped back to the full data


def build_preprocessor() -> ColumnTransformer:
    """Imputation, scaling and one-hot encoding. Column lists are detected from the data at fit time,
    so the same code works for any CSV with a target column."""
    numeric = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric, make_column_selector(dtype_include="number")),
            ("cat", categorical, make_column_selector(dtype_exclude="number")),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def normalise_inputs(df: pd.DataFrame, cfg: DataConfig = DATA) -> pd.DataFrame:
    """Light cleaning for scoring. Keeps every row (no de-duplication), so output lines up with input."""
    out = df.copy()
    for c in out.select_dtypes(include=["object", "string"]).columns:
        s = out[c].astype("string").str.strip()
        out[c] = s.replace("", pd.NA).astype("object")
    if cfg.total_charges in out.columns:
        out[cfg.total_charges] = pd.to_numeric(out[cfg.total_charges], errors="coerce")
    return out
