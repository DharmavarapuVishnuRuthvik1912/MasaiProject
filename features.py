"""Shared feature engineering for Part B (Churn Model) and Part D (Retention Copilot)."""
import numpy as np
import pandas as pd


SNAPSHOT_DATE = pd.Timestamp("2026-03-31")

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_features(
    subscribers_df: pd.DataFrame,
    recharges_df: pd.DataFrame,
    snapshot_date: pd.Timestamp = SNAPSHOT_DATE,
) -> pd.DataFrame:
    """Compute recharge aggregates as of snapshot_date and join to subscribers.

    Converts Python None values to np.nan so single-row frames fetched from SQLite
    behave identically to rows loaded from CSV.
    """
    df = subscribers_df.copy().replace({None: np.nan})

    if recharges_df.empty:
        df["n_success_6m"] = 0
        df["n_failed_6m"] = 0
        df["recency_days"] = np.nan
        return df

    rech = recharges_df.copy()
    rech["recharge_date_dt"] = pd.to_datetime(rech["recharge_date"])
    rech = rech[rech["recharge_date_dt"] <= snapshot_date].copy()

    succ = rech[rech["status"] == "success"]
    fail = rech[rech["status"] == "failed"]

    succ_agg = (
        succ.groupby("subscriber_id")
        .agg(
            n_success_6m=("recharge_id", "count"),
            last_success_date=("recharge_date_dt", "max"),
        )
        .reset_index()
    )
    fail_agg = (
        fail.groupby("subscriber_id")
        .agg(n_failed_6m=("recharge_id", "count"))
        .reset_index()
    )

    df = df.merge(succ_agg, on="subscriber_id", how="left")
    df = df.merge(fail_agg, on="subscriber_id", how="left")

    df["n_success_6m"] = df["n_success_6m"].fillna(0).astype(int)
    df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype(int)
    df["recency_days"] = (snapshot_date - df["last_success_date"]).dt.days
    df = df.drop(columns=["last_success_date"])

    return df
