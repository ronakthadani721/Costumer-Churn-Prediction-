"""Project-wide settings. Change the target or business assumptions here, not in the code."""

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "Telco-Customer-Churn.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

RANDOM_STATE = 42


@dataclass(frozen=True)
class DataConfig:
    target: str = "Churn"
    positive_label: str = "Yes"          # raw value meaning "churned"
    id_columns: tuple = ("customerID",)  # dropped before modelling
    monthly_charges: str = "MonthlyCharges"
    total_charges: str = "TotalCharges"
    tenure: str = "tenure"


@dataclass(frozen=True)
class BusinessConfig:
    # Assumptions behind the decision threshold. State them as limitations in the report.
    save_rate: float = 0.30        # share of flagged churners a retention offer keeps
    lifetime_months: int = 12      # months of revenue a saved customer is worth
    offer_cost: float = 20.0       # cost of one retention offer, per customer contacted


@dataclass(frozen=True)
class SplitConfig:
    test_size: float = 0.20
    val_size: float = 0.20         # fraction of the full data, taken from the non-test part
    random_state: int = RANDOM_STATE


DATA = DataConfig()
BUSINESS = BusinessConfig()
SPLIT = SplitConfig()

# Risk tiers on calibrated churn probability. Edges are upper bounds of Low, Medium, High; above is Critical.
RISK_EDGES = (0.25, 0.50, 0.75)
RISK_LABELS = ("Low", "Medium", "High", "Critical")
N_SEGMENTS = 4
