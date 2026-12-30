import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import BUSINESS, MODEL_DIR, BusinessConfig
from src.predict import load_bundle, predict_churn, predict_frame
from src.retention import choose_threshold, expected_net_value, recommend_actions, revenue_at_risk, risk_tier

MODEL_PATH = MODEL_DIR / "churn_pipeline.joblib"
needs_model = pytest.mark.skipif(not MODEL_PATH.exists(), reason="run `python -m src.train` first")

CUSTOMER = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No", "tenure": 2,
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "Yes", "StreamingMovies": "No", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", "MonthlyCharges": 85.5,
    "TotalCharges": "170.1",
}


# ---------- retention rules (no model needed) ----------

def test_risk_tier_boundaries():
    # Edges are upper bounds: <= 0.25 is Low, <= 0.50 Medium, <= 0.75 High, above that Critical.
    tiers = risk_tier([0.0, 0.25, 0.2501, 0.5, 0.5001, 0.75, 0.7501, 0.99])
    assert list(tiers) == ["Low", "Low", "Medium", "Medium", "High", "High", "Critical", "Critical"]


def test_expected_net_value_matches_formula():
    cfg = BusinessConfig(save_rate=0.5, lifetime_months=10, offer_cost=5.0)
    v = expected_net_value([0.2], [100.0], cfg)[0]
    assert v == pytest.approx(0.2 * 0.5 * 10 * 100 - 5.0)


def test_threshold_maximises_net_value_on_grid():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 2000)
    y = (rng.uniform(0, 1, 2000) < p).astype(int)  # calibrated by construction
    monthly = np.full(2000, 80.0)
    t, sweep = choose_threshold(p, monthly, y, BUSINESS)
    assert sweep.loc[sweep.threshold == t, "net_value"].item() == sweep["net_value"].max()


def test_threshold_is_high_when_offers_are_expensive():
    p = np.linspace(0.01, 0.99, 99)
    y = (p > 0.5).astype(int)
    t_cheap, _ = choose_threshold(p, np.full(99, 80.0), y, BusinessConfig(offer_cost=1.0))
    t_dear, _ = choose_threshold(p, np.full(99, 80.0), y, BusinessConfig(offer_cost=500.0))
    assert t_dear >= t_cheap


def test_revenue_at_risk_is_sum_of_monthly_times_probability():
    assert revenue_at_risk([0.5, 0.2], [100, 50]) == pytest.approx(60.0)


def test_actions_target_price_sensitive_month_to_month_with_discount():
    acts = recommend_actions("High", "price-sensitive month-to-month", 30, "Month-to-month", 40)
    assert any("discount" in a for a in acts)


def test_low_risk_gets_no_retention_offer():
    acts = recommend_actions("Low", "high-value loyal", 60, "Two year", 120)
    assert acts == ["No action beyond standard communications."]


# ---------- saved model ----------

@needs_model
def test_reloaded_model_gives_identical_predictions(tmp_path):
    bundle = load_bundle()
    raw = pd.read_csv(MODEL_DIR.parent / "data" / "Telco-Customer-Churn.csv").head(200)
    p1 = predict_frame(raw, bundle)["churn_probability"].to_numpy()
    joblib.dump(bundle, tmp_path / "copy.joblib")
    again = joblib.load(tmp_path / "copy.joblib")
    p2 = predict_frame(raw, again)["churn_probability"].to_numpy()
    assert np.array_equal(p1, p2)


@needs_model
def test_predict_churn_returns_valid_output():
    out = predict_churn(CUSTOMER)
    assert 0.0 <= out["probability"] <= 1.0
    assert out["label"] in (0, 1)
    assert out["risk_tier"] in ("Low", "Medium", "High", "Critical")
    assert out["label"] == int(out["probability"] >= out["threshold"])


@needs_model
def test_predict_handles_blank_total_charges_for_new_customer():
    new = {**CUSTOMER, "tenure": 0, "TotalCharges": " "}
    out = predict_churn(new)
    assert 0.0 <= out["probability"] <= 1.0


@needs_model
def test_predict_frame_keeps_every_row_including_duplicates():
    df = pd.DataFrame([CUSTOMER, CUSTOMER])
    out = predict_frame(df)
    assert len(out) == 2
    assert out["churn_probability"].iloc[0] == pytest.approx(out["churn_probability"].iloc[1])


@needs_model
def test_predict_raises_on_missing_column():
    bad = {k: v for k, v in CUSTOMER.items() if k != "Contract"}
    with pytest.raises(ValueError, match="Contract"):
        predict_churn(bad)
