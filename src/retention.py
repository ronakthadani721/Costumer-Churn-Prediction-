"""Business rules: risk tiers, decision threshold, revenue at risk and retention actions.

The threshold is chosen by expected value, not by a fixed F1 or recall target:
    net value of contacting a customer with calibrated probability p
        = p * save_rate * lifetime_months * monthly_charge  -  offer_cost
A customer is contacted when this is positive. The threshold is the cut-off that maximises the total
net value over the validation set, so the assumptions in config.BUSINESS directly drive the answer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import BUSINESS, RISK_EDGES, RISK_LABELS, BusinessConfig


def risk_tier(prob) -> np.ndarray:
    """Map probabilities to Low / Medium / High / Critical."""
    prob = np.asarray(prob, dtype=float)
    idx = np.digitize(prob, RISK_EDGES, right=True)
    return np.array(RISK_LABELS)[idx]


def expected_net_value(prob, monthly, cfg: BusinessConfig = BUSINESS) -> np.ndarray:
    """Expected value of one retention offer per customer, in currency units."""
    prob = np.asarray(prob, dtype=float)
    monthly = np.asarray(monthly, dtype=float)
    saved_revenue = cfg.save_rate * cfg.lifetime_months * monthly
    return prob * saved_revenue - cfg.offer_cost


def choose_threshold(prob, monthly, y_true, cfg: BusinessConfig = BUSINESS, grid=None):
    """Pick the probability cut-off that maximises total expected net value. Returns (threshold, sweep_df)."""
    prob = np.asarray(prob, dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    grid = np.round(np.arange(0.01, 0.99, 0.01), 2) if grid is None else np.asarray(grid)
    rows = []
    total_churners = y_true.sum()
    net = expected_net_value(prob, monthly, cfg)
    for t in grid:
        flagged = prob >= t
        tp = int((flagged & (y_true == 1)).sum())
        fp = int((flagged & (y_true == 0)).sum())
        fn = int(total_churners - tp)
        rows.append(
            {
                "threshold": float(t),
                "flagged": int(flagged.sum()),
                "flagged_rate": float(flagged.mean()),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "recall": tp / total_churners if total_churners else 0.0,
                "precision": tp / (tp + fp) if (tp + fp) else 0.0,
                "net_value": float(net[flagged].sum()),
                "offers_cost": float(cfg.offer_cost * flagged.sum()),
            }
        )
    sweep = pd.DataFrame(rows)
    best = float(sweep.loc[sweep["net_value"].idxmax(), "threshold"])
    return best, sweep


def revenue_at_risk(prob, monthly) -> float:
    """Expected monthly revenue lost: sum of monthly charges times churn probability."""
    return float(np.sum(np.asarray(monthly, dtype=float) * np.asarray(prob, dtype=float)))


def recommend_actions(tier: str, segment: str, tenure, contract: str, monthly) -> list[str]:
    """Rule-based retention actions from risk tier, segment and account facts."""
    if tier == "Low":
        return ["No action beyond standard communications."]
    actions: list[str] = []
    month_to_month = contract == "Month-to-month"
    if "price-sensitive" in segment and month_to_month:
        actions.append("Offer a 15% discount for 3 months, conditional on moving to a 12-month contract.")
    elif month_to_month:
        actions.append("Offer a contract-upgrade incentive (one month free on a 12-month plan).")
    if tenure is not None and tenure <= 12:
        actions.append("Schedule an onboarding call to check the service is set up and used.")
    if "high-value" in segment:
        actions.append("Assign a loyalty reward and a named account contact.")
    if tier == "Critical":
        actions.append("Escalate to a retention specialist within 48 hours.")
    if tier == "High" and not actions:
        actions.append("Send a personalised check-in and usage tips.")
    return actions or ["Send a personalised check-in and usage tips."]
