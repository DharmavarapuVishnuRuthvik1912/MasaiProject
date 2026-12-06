"""Part A — Data Foundation: Audit, Clean, Store, and Query."""
import os
import shutil
import sqlite3
import numpy as np
import pandas as pd


RAW_DIR = os.path.join("data", "raw")
CLEAN_DIR = os.path.join("data", "clean")
DB_PATH = os.path.join("data", "tataplay.db")
SQL_PATH = os.path.join("sql", "queries.sql")


def audit_table(df: pd.DataFrame, name: str) -> None:
    """Print shape, dtypes, and missing-value counts/percentages for a raw table."""
    print(f"\n=== AUDIT: {name} ===")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_count": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
    })
    print(summary.to_string())


def main() -> None:
    os.makedirs(CLEAN_DIR, exist_ok=True)
    os.makedirs("sql", exist_ok=True)

    subs_raw = pd.read_csv(os.path.join(RAW_DIR, "subscribers.csv"))
    rech_raw = pd.read_csv(os.path.join(RAW_DIR, "recharges.csv"))
    plans_raw = pd.read_csv(os.path.join(RAW_DIR, "plans.csv"))

    # 1. Audit raw tables
    audit_table(subs_raw, "subscribers.csv")
    audit_table(rech_raw, "recharges.csv")

    print("\n--- Specific Raw Audit Checkpoints ---")
    print("subscribers exact duplicates:", int(subs_raw.duplicated().sum()))
    print("subscribers distinct subscriber_id:", int(subs_raw["subscriber_id"].nunique()))
    print("subscribers blank age:", int(subs_raw["age"].isna().sum()))
    print(
        "subscribers age outside 10-100:",
        int(((subs_raw["age"] < 10) | (subs_raw["age"] > 100)).sum()),
    )
    print("subscribers blank payment_mode:", int(subs_raw["payment_mode"].isna().sum()))
    print("subscribers distinct raw city spellings:", int(subs_raw["city"].nunique(dropna=True)))
    print(
        "subscribers distinct raw auto_renew spellings:",
        int(subs_raw["auto_renew"].nunique(dropna=True)),
    )
    print(
        "subscribers blank next_cycle_recharge_inr:",
        int(subs_raw["next_cycle_recharge_inr"].isna().sum()),
    )

    non_numeric_amt = pd.to_numeric(rech_raw["amount_inr"], errors="coerce").isna().sum()
    orphan_recharges = (~rech_raw["subscriber_id"].isin(subs_raw["subscriber_id"])).sum()
    print("recharges exact duplicates:", int(rech_raw.duplicated().sum()))
    print("recharges distinct recharge_id:", int(rech_raw["recharge_id"].nunique()))
    print("recharges non-plain-numeric amount_inr:", int(non_numeric_amt))
    print("recharges distinct raw status spellings:", int(rech_raw["status"].nunique(dropna=True)))
    print("recharges orphan subscriber_id rows:", int(orphan_recharges))

    # 2. Clean subscribers (leave missing values unfilled)
    subs = subs_raw.drop_duplicates().copy()

    city_map = {
        "chennai": "Chennai",
        "madras": "Chennai",
        "mumbai": "Mumbai",
        "bombay": "Mumbai",
        "bengaluru": "Bengaluru",
        "bangalore": "Bengaluru",
        "delhi": "Delhi",
        "new delhi": "Delhi",
        "hyderabad": "Hyderabad",
        "hyd": "Hyderabad",
        "pune": "Pune",
        "kolkata": "Kolkata",
        "calcutta": "Kolkata",
    }
    subs["city"] = subs["city"].astype(str).str.strip().str.lower().map(city_map)

    auto_map = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}
    subs["auto_renew"] = subs["auto_renew"].astype(str).str.strip().str.lower().map(auto_map)

    subs.loc[(subs["age"] < 10) | (subs["age"] > 100), "age"] = np.nan

    print("\n--- Clean Subscribers Checkpoints ---")
    print("Remaining rows:", len(subs))
    print("City counts:\n", subs["city"].value_counts().to_dict())
    print("auto_renew counts:\n", subs["auto_renew"].value_counts().to_dict())
    print("Missing age:", int(subs["age"].isna().sum()))
    print("Missing payment_mode:", int(subs["payment_mode"].isna().sum()))
    print(f"Churned subscribers: {int(subs['churned'].sum())} ({subs['churned'].mean()*100:.2f}%)")

    # 3. Clean recharges
    rech = rech_raw.drop_duplicates().copy()
    rech = rech[rech["subscriber_id"].isin(subs["subscriber_id"])].copy()
    rech["status"] = rech["status"].astype(str).str.strip().str.lower()

    numeric_amt = pd.to_numeric(rech["amount_inr"], errors="coerce")
    rebuilt_count = int(numeric_amt.isna().sum())
    monthly_lookup = subs.set_index("subscriber_id")["monthly_recharge_inr"]
    rech["amount_inr"] = numeric_amt.fillna(rech["subscriber_id"].map(monthly_lookup)).astype(int)
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"]).dt.strftime("%Y-%m-%d")

    print("\n--- Clean Recharges Checkpoints ---")
    print("Remaining rows:", len(rech))
    print("Amounts rebuilt:", rebuilt_count)
    print("Status counts:", rech["status"].value_counts().to_dict())
    succ_total = int(rech.loc[rech["status"] == "success", "amount_inr"].sum())
    print("Total successful recharge amount INR:", succ_total)

    # Save clean tables
    subs.to_csv(os.path.join(CLEAN_DIR, "subscribers.csv"), index=False)
    rech.to_csv(os.path.join(CLEAN_DIR, "recharges.csv"), index=False)
    shutil.copyfile(os.path.join(RAW_DIR, "plans.csv"), os.path.join(CLEAN_DIR, "plans.csv"))

    # 4. Store in SQLite and execute queries from sql/queries.sql
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    with sqlite3.connect(DB_PATH) as conn:
        subs.to_sql("subscribers", conn, index=False, if_exists="replace")
        rech.to_sql("recharges", conn, index=False, if_exists="replace")
        plans_raw.to_sql("plans", conn, index=False, if_exists="replace")

        with open(SQL_PATH, "r", encoding="utf-8") as f:
            raw_sql = f.read()

        queries = [q.strip() for q in raw_sql.split(";") if q.strip()]
        print("\n=== SQL QUERY RESULTS ===")
        for idx, query in enumerate(queries, start=1):
            res = pd.read_sql_query(query, conn)
            print(f"\n--- Q{idx} ---")
            if idx == 3:
                rank1_counts = (
                    res[res["rnk"] == 1].groupby("city")["subscriber_id"].count().to_dict()
                )
                print("Subscribers with RANK() = 1 per city:", rank1_counts)
                print("Kolkata top 4 rows:")
                print(res[res["city"] == "Kolkata"].head(4).to_string(index=False))
            else:
                print(res.to_string(index=False))

    # Pandas cross-check on Q1
    merged_q1 = (
        rech[rech["status"] == "success"]
        .merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id")
        .merge(plans_raw[["plan_id", "plan_name"]], on="plan_id")
    )
    q1_pd = (
        merged_q1.groupby("plan_name", as_index=False)
        .agg(
            total_revenue_inr=("amount_inr", "sum"),
            avg_revenue_inr=("amount_inr", "mean"),
            distinct_subscribers=("subscriber_id", "nunique"),
        )
        .sort_values("total_revenue_inr", ascending=False)
    )
    q1_pd["avg_revenue_inr"] = q1_pd["avg_revenue_inr"].round(2)
    print("\nPandas confirmation for Q1 (top row):")
    print(q1_pd.head(1).to_string(index=False))


if __name__ == "__main__":
    main()
