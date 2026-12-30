import numpy as np
import pandas as pd
import pytest

from src.config import MODEL_DIR
from src.explain import global_importance, plain_language_drivers
from src.features import add_features
from src.preprocessing import clean, normalise_inputs, split_data
from src.segmentation import assign_segments, fit_segments, name_segments
from src.config import DATA_PATH

needs_model = pytest.mark.skipif(not (MODEL_DIR / "churn_pipeline.joblib").exists(), reason="train first")


def test_global_importance_sorted_and_non_negative():
    vals = np.array([[1.0, -2.0, 0.0], [-1.0, 2.0, 0.0]])
    imp = global_importance(vals, ["a", "b", "c"])
    assert list(imp["feature"]) == ["b", "a", "c"]
    assert (imp["mean_abs_shap"] >= 0).all()


def test_plain_drivers_split_up_and_down_and_use_flag_wording():
    names = ["is_month_to_month", "tenure", "Contract_One year"]
    values = np.array([0.8, -0.5, -0.2])
    feat = pd.Series({"is_month_to_month": 1, "tenure": 3.0})
    out = plain_language_drivers(values, names, feat, ["Contract"])
    assert out["increase_churn"] == ["Being on a month-to-month contract raises the churn risk."]
    assert any("tenure of 3 months lowers" in s for s in out["decrease_churn"])
    assert any("Contract of 'One year' lowers" in s for s in out["decrease_churn"])


@needs_model
def test_segment_names_are_unique_and_cover_all_customers():
    cleaned, _ = clean(pd.read_csv(DATA_PATH))
    train, _, _ = split_data(cleaned)
    scaler, km, _, _ = fit_segments(cleaned, train.index)
    ids = assign_segments(cleaned, scaler, km)
    names = name_segments(cleaned, ids)
    assert len(set(names.values())) == len(names)
    assert set(ids) <= set(names)


def test_segmentation_is_deterministic_on_fixed_seed():
    cleaned, _ = clean(pd.read_csv(DATA_PATH))
    train, _, _ = split_data(cleaned)
    a = fit_segments(cleaned, train.index)[1].cluster_centers_
    b = fit_segments(cleaned, train.index)[1].cluster_centers_
    np.testing.assert_allclose(a, b)
