"""Feature building for the churn model. Used by part_b.py and copilot.py."""
import numpy as np
import pandas as pd

SNAPSHOT = pd.Timestamp("2026-03-31")  # end of the observation window

NUMERIC = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week",
           "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d",
           "n_success_6m", "n_failed_6m", "recency_days"]
CATEGORICAL = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURES = NUMERIC + CATEGORICAL
LEAKY = ["closure_request_logged", "next_cycle_recharge_inr"]  # not known at prediction time
TARGET = "churned"


def recharge_features(recharges, snapshot=SNAPSHOT):
    """Success count, failed count and days since last success, per subscriber."""
    r = recharges.copy()
    r["recharge_date"] = pd.to_datetime(r["recharge_date"])
    r = r[r["recharge_date"] <= snapshot]
    succ = r[r["status"] == "success"]
    out = pd.DataFrame({
        "n_success_6m": succ.groupby("subscriber_id").size(),
        "n_failed_6m": r[r["status"] == "failed"].groupby("subscriber_id").size(),
        "recency_days": (snapshot - succ.groupby("subscriber_id")["recharge_date"].max()).dt.days,
    })
    out.index.name = "subscriber_id"
    return out.reset_index()


def build_model_table(subscribers, recharges, snapshot=SNAPSHOT):
    """Subscribers plus recharge features. No recharges -> counts 0, recency stays NaN."""
    subs = subscribers.replace({None: np.nan})  # SQLite gives None for missing values
    t = subs.merge(recharge_features(recharges, snapshot), on="subscriber_id", how="left")
    t[["n_success_6m", "n_failed_6m"]] = t[["n_success_6m", "n_failed_6m"]].fillna(0).astype(int)
    t["recency_days"] = t["recency_days"].astype(float)
    return t
