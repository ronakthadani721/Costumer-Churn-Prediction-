# Churn Prediction: Plan

## Stages (each verified before the next)
1. Plan and scaffold (this file, repo tree, pinned requirements)
2. Data processing: `src/preprocessing.py`, `src/features.py`, unit tests
3. EDA notebook: `notebooks/01_eda.ipynb`
4. Modelling notebook: `notebooks/02_modeling.ipynb`, `src/train.py`, `src/predict.py`, model artefacts in `models/`
5. Extras: `src/explain.py` (SHAP), `src/segmentation.py` (KMeans), `src/retention.py` (actions and revenue at risk)
6. Streamlit app: `app/app.py` plus pages (Overview, Predict, Segments, Performance, Explainability, Batch, Project)
7. Final verification, `README.md`, summary report in `reports/`

## Data decisions
- Source: IBM Telco Customer Churn, 7,043 rows, 21 columns, target `Churn` (26.5% Yes).
- Configurable: any CSV works via `--target` and `--positive` settings in `src/config.py`.
- `TotalCharges` is text in the raw file. Blank strings (11 rows, all `tenure == 0`) become NaN. Imputed inside the pipeline with the median, and `avg_monthly_spend` falls back to `MonthlyCharges` for tenure 0.
- `customerID` is dropped (identifier, no signal).
- Exact duplicates and duplicate IDs are dropped before splitting (none found in Telco, but the code checks).

## Leakage guard
- Feature engineering uses only columns known at scoring time. No feature is derived from `Churn`.
- All imputation, encoding and scaling sit inside one sklearn Pipeline fitted on the training split only.
- Split first (stratified, seed 42), then everything else. Validation is used for calibration and threshold choice. Test is touched once, for final metrics.
- Hyperparameter search uses CV on the training split only.

## Split
- Stratified 60 / 20 / 20 (train / validation / test), `random_state=42`.

## Modelling
- Models: Logistic Regression (`class_weight="balanced"`), Decision Tree, Random Forest, XGBoost.
- Imbalance: class weights (`class_weight`, `scale_pos_weight`). No SMOTE, so no resampling inside folds is needed and no leakage risk.
- Tuning: RandomizedSearchCV, stratified 5-fold, scoring `average_precision` (PR-AUC).
- Calibration: sigmoid calibration fitted on validation (isotonic needs more data than the validation split has for stable results; revisit if validation grows).
- Selection metric: PR-AUC on validation, then recall at the chosen threshold.

## Threshold (business rule)
- Cost of missing a churner (false negative): `save_rate * lifetime_months * MonthlyCharges`, the revenue a successful retention saves.
- Cost of an offer (false positive): `offer_cost`, the discount given to a customer who would have stayed.
- Expected net value of flagging a customer with calibrated probability p: `p * save_rate * lifetime_months * MonthlyCharges - offer_cost`.
- Threshold: the cut-off that maximises total expected net value on validation, reported with recall, precision and the sensitivity to the assumptions.
- Assumptions (`save_rate`, `lifetime_months`, `offer_cost`) live in `src/config.py` and are stated as limitations.

## Quality bar
- Fixed seeds, pinned `requirements.txt`.
- Unit tests for preprocessing and prediction (`tests/`).
- Reloaded model must give identical predictions (checked in `train.py` and in a test).
