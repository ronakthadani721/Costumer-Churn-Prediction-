# Customer churn prediction

End-to-end churn project: clean data, train and calibrate models, pick a decision threshold on business
value, explain predictions with SHAP, segment customers, recommend retention actions, and serve it all in a
Streamlit dashboard.

## Run order

```bash
# 1. Environment (Python 3.13, pinned versions)
pip install -r requirements.txt

# 2. Data: already in data/Telco-Customer-Churn.csv (IBM Telco sample). Any CSV with a target works:
#    edit DataConfig in src/config.py (target, positive_label, id_columns).

# 3. EDA notebook (optional, independent of the model)
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb

# 4. Train, tune, calibrate, select, threshold, save models/churn_pipeline.joblib and model_metadata.json
python -m src.train

# 5. Extras: SHAP plots, segments, retention actions, revenue at risk
python -m src.run_extras

# 6. Modelling notebook (reads the artefacts from steps 4 and 5)
jupyter nbconvert --to notebook --execute --inplace notebooks/02_modeling.ipynb

# 7. Tests
python -m pytest tests -q

# 8. Dashboard
streamlit run app/app.py
```

## Layout

| Path | What it holds |
|---|---|
| `data/` | Raw CSV |
| `notebooks/01_eda.ipynb`, `02_modeling.ipynb` | EDA with one insight per chart; modelling and evaluation |
| `src/config.py` | Target, business assumptions, split, risk tiers |
| `src/preprocessing.py` | Cleaning, stratified split, sklearn preprocessing pipeline |
| `src/features.py` | Row-wise feature engineering (no target use) |
| `src/train.py` | Model zoo, RandomizedSearchCV, calibration, threshold, save and reload check |
| `src/predict.py` | `predict_churn(customer_dict)` and batch scoring |
| `src/explain.py` | SHAP: TreeExplainer / LinearExplainer, global plots, plain-language drivers |
| `src/segmentation.py` | KMeans segments with plain-language names |
| `src/retention.py` | Risk tiers, expected-value threshold, revenue at risk, retention actions |
| `src/run_extras.py` | Writes SHAP plots, segments and summaries to `reports/` |
| `models/` | `churn_pipeline.joblib` (calibrated pipeline and base pipeline), `model_metadata.json` |
| `app/app.py`, `app/pages/` | Overview, Customer prediction, Segmentation, Model performance, Explainability, Batch scoring, Project |
| `reports/` | Plan, threshold analysis, calibration, SHAP outputs, scored customers |
| `tests/` | Unit tests for preprocessing, features, prediction, retention, SHAP helpers and segmentation |

## Reproducibility and leakage

- Fixed seed 42 everywhere. Re-running `src.train` reproduces the test metrics exactly (checked).
- Imputation, scaling and encoding live inside the sklearn Pipeline, fitted on the training split only.
- Split first (stratified 60 / 20 / 20). Validation is used for calibration and threshold; test is used once.
- Features are row-wise and never read the target (a unit test flips the target and checks features are unchanged).
- No SMOTE: imbalance is handled with class weights, so no resampling step can leak across folds.

## Configuration

Business assumptions are in `src/config.py` (`BusinessConfig`): `save_rate`, `lifetime_months`, `offer_cost`.
They drive the decision threshold. Change them and rerun `src.train` and `src.run_extras`.
