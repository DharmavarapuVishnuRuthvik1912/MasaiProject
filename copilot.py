"""Part D (Task 5) — End-to-End Retention Copilot combining SQLite, Churn Model, Segments, and RAG."""
import json
import os
import sqlite3
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, ValidationError

import mock_llm
from features import ALL_FEATURES, build_features
from llm_client import call_llm
from part_d_tasks import POL_DIR, build_policy_collection, retrieve


DB_PATH = os.path.join("data", "tataplay.db")
OUT_DIR = "outputs"


class RetentionBrief(BaseModel):
    """Validated JSON output schema for retention desk briefs."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def derive_risk_band(prob: float) -> str:
    """Map churn probability to High (>=0.40), Medium (>=0.20), or Low."""
    if prob >= 0.40:
        return "High"
    if prob >= 0.20:
        return "Medium"
    return "Low"


def build_brief(
    subscriber_id: str,
    conn: sqlite3.Connection,
    model,
    segments_df: pd.DataFrame,
    priority_df: pd.DataFrame,
    policy_collection,
    valid_policy_files: set[str],
) -> dict:
    """Build and validate a grounded retention brief for a single subscriber."""
    # (i) Read subscriber and recharges from SQLite and build feature row via features.py
    sub_df = pd.read_sql_query(
        "SELECT * FROM subscribers WHERE subscriber_id = ?",
        conn,
        params=(subscriber_id,),
    )
    rech_df = pd.read_sql_query(
        "SELECT * FROM recharges WHERE subscriber_id = ?",
        conn,
        params=(subscriber_id,),
    )
    feat_df = build_features(sub_df, rech_df).replace({None: np.nan})

    tenure_months = int(feat_df["tenure_months"].iloc[0])
    n_failed = int(feat_df["n_failed_6m"].iloc[0])

    # (ii) Re-score with saved churn model and assert 4-decimal agreement with priority file
    prob_file = float(
        priority_df.loc[priority_df["subscriber_id"] == subscriber_id, "churn_probability"].iloc[0]
    )
    prob_model = float(model.predict_proba(feat_df[ALL_FEATURES])[:, 1][0])
    assert abs(prob_file - prob_model) < 1e-4, (
        f"Probability mismatch for {subscriber_id}: file={prob_file:.6f} vs model={prob_model:.6f}"
    )
    risk_band = derive_risk_band(prob_model)

    # (iii) Read segment name
    segment_name = str(
        segments_df.loc[segments_df["subscriber_id"] == subscriber_id, "segment_name"].iloc[0]
    )

    # (iv) Retrieve top-3 policy chunks
    query = (
        f"retention offer for a {risk_band} risk subscriber with "
        f"{tenure_months} months tenure and {n_failed} failed recharges"
    )
    hits = retrieve(policy_collection, query, k=3)
    ctx_block = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)

    # (v) Build exact prompt format required by the retention brief writer
    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    sys_msg = (
        "RETENTION BRIEF. Reply with one JSON object only using only the policy context.\n"
        f"{parser.get_format_instructions()}"
    )
    user_msg = (
        f"FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure_months}\n"
        f"failed_recharges_6m: {n_failed}\n"
        f"segment: {segment_name}\n\n"
        f"POLICY CONTEXT:\n{ctx_block}"
    )
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]

    # (vi) Parse, validate with Pydantic, and enforce consistency checks (with retry)
    brief_obj = None
    for attempt in range(1, 4):
        raw_reply = call_llm(messages, temperature=0.0, max_tokens=250)
        try:
            candidate = parser.invoke(raw_reply)
            if candidate.subscriber_id != subscriber_id:
                raise ValueError(f"Expected subscriber_id={subscriber_id}, got {candidate.subscriber_id}")
            if candidate.risk_band != risk_band:
                raise ValueError(f"Expected risk_band={risk_band}, got {candidate.risk_band}")
            if candidate.policy_source not in valid_policy_files:
                raise ValueError(f"Unknown policy_source={candidate.policy_source}")
            brief_obj = candidate
            break
        except (OutputParserException, ValidationError, ValueError) as err:
            messages.append({"role": "assistant", "content": raw_reply})
            messages.append({"role": "user", "content": f"VALIDATION ERROR: {err}"})

    if brief_obj is None:
        raise RuntimeError(f"Failed to produce valid brief for {subscriber_id} after retries.")

    return {
        "facts": {
            "subscriber_id": subscriber_id,
            "churn_probability": round(prob_model, 6),
            "risk_band": risk_band,
            "tenure_months": tenure_months,
            "failed_recharges_6m": n_failed,
            "segment": segment_name,
        },
        "brief": json.loads(brief_obj.model_dump_json()),
    }


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    mock_llm.reset()

    priority_df = pd.read_csv(os.path.join(OUT_DIR, "retention_priority.csv"))
    segments_df = pd.read_csv(os.path.join(OUT_DIR, "segments.csv"))
    model = joblib.load(os.path.join(OUT_DIR, "churn_model.joblib"))
    policy_col, _ = build_policy_collection(size=400, overlap=60, name="copilot_policies")
    valid_policy_files = set(os.listdir(POL_DIR))

    records = []
    with sqlite3.connect(DB_PATH) as conn:
        for sid in priority_df["subscriber_id"]:
            records.append(
                build_brief(
                    subscriber_id=sid,
                    conn=conn,
                    model=model,
                    segments_df=segments_df,
                    priority_df=priority_df,
                    policy_collection=policy_col,
                    valid_policy_files=valid_policy_files,
                )
            )

    out_path = os.path.join(OUT_DIR, "retention_briefs.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    bands = pd.Series([r["brief"]["risk_band"] for r in records]).value_counts().to_dict()
    actions = pd.Series([r["brief"]["recommended_action"] for r in records]).value_counts().to_dict()
    sources = pd.Series([r["brief"]["policy_source"] for r in records]).value_counts().to_dict()

    print(f"Generated {len(records)}/15 valid retention briefs -> {out_path}")
    print("Risk band counts:", bands)
    print("Recommended action counts:", actions)
    print("Policy source counts:", sources)


if __name__ == "__main__":
    main()
