import numpy as np
import pandas as pd
import pytest

from src.config import DataConfig, SplitConfig
from src.features import add_features
from src.preprocessing import build_preprocessor, clean, split_data


def make_raw(n=200, seed=0):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(0, 72, n)
    monthly = rng.uniform(20, 110, n).round(2)
    total = (tenure * monthly).round(2).astype(str)
    total = np.where(tenure == 0, " ", total)  # blank text for tenure 0, as in the raw Telco file
    return pd.DataFrame(
        {
            "customerID": [f"C{i:05d}" for i in range(n)],
            "gender": rng.choice(["Male", "Female"], n),
            "SeniorCitizen": rng.integers(0, 2, n),
            "tenure": tenure,
            "PhoneService": rng.choice(["Yes", "No"], n),
            "OnlineSecurity": rng.choice(["Yes", "No", "No internet service"], n),
            "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n),
            "PaymentMethod": rng.choice(["Electronic check", "Bank transfer (automatic)"], n),
            "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n),
            "MonthlyCharges": monthly,
            "TotalCharges": total,
            "Churn": rng.choice(["Yes", "No"], n, p=[0.3, 0.7]),
        }
    )


# ---------- clean ----------

def test_clean_converts_total_charges_and_blanks_to_numeric_with_nan():
    cleaned, log = clean(make_raw())
    assert pd.api.types.is_numeric_dtype(cleaned["TotalCharges"])
    assert cleaned.loc[cleaned.tenure == 0, "TotalCharges"].isna().all()
    assert any("blank" in line for line in log)


def test_clean_maps_target_to_binary():
    cleaned, _ = clean(make_raw())
    assert set(cleaned["Churn"].unique()) <= {0, 1}
    assert cleaned["Churn"].dtype.kind == "i"


def test_clean_drops_identifier_and_exact_duplicates():
    raw = pd.concat([make_raw(50), make_raw(50)], ignore_index=True)  # rows 50+ repeat rows 0-49 in every column
    cleaned, log = clean(raw)
    assert "customerID" not in cleaned.columns
    assert len(cleaned) == 50
    assert any("duplicate" in line for line in log)


def test_clean_raises_on_missing_target():
    with pytest.raises(KeyError):
        clean(make_raw(), DataConfig(target="Nope"))


def test_clean_is_configurable_for_other_target_names():
    raw = make_raw().rename(columns={"Churn": "Left"})
    cleaned, _ = clean(raw, DataConfig(target="Left"))
    assert "Left" in cleaned.columns and set(cleaned["Left"].unique()) <= {0, 1}


# ---------- split ----------

def test_split_is_stratified_disjoint_and_deterministic():
    cleaned, _ = clean(make_raw(400))
    a = split_data(cleaned, cfg=SplitConfig())
    b = split_data(cleaned, cfg=SplitConfig())
    total = sum(len(p) for p in a)
    assert total == len(cleaned)
    for x, y in zip(a, b):
        pd.testing.assert_frame_equal(x, y)  # fixed seed gives identical split
    rates = [p["Churn"].mean() for p in a]
    assert max(rates) - min(rates) < 0.05  # stratification keeps the churn rate similar


# ---------- features ----------

def test_add_features_avg_spend_falls_back_to_monthly_for_zero_tenure():
    cleaned, _ = clean(make_raw(300))
    f = add_features(cleaned)
    zero = f[f.tenure == 0]
    assert len(zero) > 0
    np.testing.assert_allclose(zero["avg_monthly_spend"], zero["MonthlyCharges"])
    pos = f[f.tenure > 0]
    np.testing.assert_allclose(pos["avg_monthly_spend"], pos["TotalCharges"] / pos["tenure"])


def test_add_features_counts_services_and_flags_contracts():
    df = pd.DataFrame(
        {
            "tenure": [5],
            "MonthlyCharges": [50.0],
            "TotalCharges": [250.0],
            "PhoneService": ["Yes"],
            "OnlineSecurity": ["Yes"],
            "TechSupport": ["No"],
            "Contract": ["Month-to-month"],
            "PaymentMethod": ["Bank transfer (automatic)"],
            "InternetService": ["DSL"],
        }
    )
    f = add_features(df).iloc[0]
    assert f["n_services"] == 2
    assert f["is_month_to_month"] == 1 and f["is_long_contract"] == 0
    assert f["is_autopay"] == 1
    assert f["has_internet"] == 1
    assert f["tenure_group"] == "0-1 yr"


def test_features_do_not_read_the_target():
    cleaned, _ = clean(make_raw(300))
    flipped = cleaned.copy()
    flipped["Churn"] = 1 - flipped["Churn"]
    a = add_features(cleaned).drop(columns="Churn")
    b = add_features(flipped).drop(columns="Churn")
    pd.testing.assert_frame_equal(a, b)  # features identical regardless of target


# ---------- pipeline leakage ----------

def test_preprocessor_fits_only_on_training_data():
    cleaned, _ = clean(make_raw(400))
    feats = add_features(cleaned)
    train, val, _ = split_data(feats)
    X_train = train.drop(columns="Churn")
    X_val = val.drop(columns="Churn")

    pre = build_preprocessor().fit(X_train)
    num_step = pre.named_transformers_["num"].named_steps["impute"]
    numeric_cols = list(X_train.select_dtypes(include="number").columns)
    expected_medians = X_train[numeric_cols].median().to_numpy()
    np.testing.assert_allclose(num_step.statistics_, expected_medians)  # medians from train only

    out = pre.transform(X_val)
    assert not np.isnan(out).any()
    assert out.shape[1] == pre.transform(X_train).shape[1]  # same columns for any split


def test_preprocessor_handles_unseen_category_without_error():
    cleaned, _ = clean(make_raw(300))
    feats = add_features(cleaned)
    train, val, _ = split_data(feats)
    pre = build_preprocessor().fit(train.drop(columns="Churn"))
    unseen = val.drop(columns="Churn").copy()
    unseen["Contract"] = "Five year"  # never seen in training
    assert pre.transform(unseen).shape[0] == len(unseen)
