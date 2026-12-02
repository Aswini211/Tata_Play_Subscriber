"""Part D5: retention briefs for the 15 subscribers in retention_priority.csv."""
import json
import os
import sqlite3
from collections import Counter
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

import mock_llm
from features import FEATURES, SNAPSHOT, build_model_table
from llm_client import STATS, lc_llm, reset_stats
from rag import format_context, policy_files, retrieve
from report import Report

DB = os.path.join("data", "tataplay.db")
MAX_RETRIES = 2
POLICY_FILES = set(policy_files())
rep = Report(os.path.join("outputs", "reports", "part_d5.md"))


class RetentionBrief(BaseModel):
    """One retention brief."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


PARSER = PydanticOutputParser(pydantic_object=RetentionBrief)
SYSTEM = ("RETENTION BRIEF. You write retention briefs for the retention desk. Reply with one JSON object only, "
          "with no text before or after it. Use only the policy context below to choose the recommended action, "
          "and set policy_source to the file name of the policy you used.\n" + PARSER.get_format_instructions())

_model, _priority, _segments = None, None, None


def risk_band(p):
    """>= 0.40 High, >= 0.20 Medium, else Low."""
    return "High" if p >= 0.40 else ("Medium" if p >= 0.20 else "Low")


def expected_offer(band, tenure, n_failed):
    """Offer the policy says this subscriber should get."""
    if band == "High" and n_failed >= 3:
        return "auto-renew setup call and 7 day grace extension"
    if band == "High" and tenure >= 12:
        return "loyalty discount of 15 percent"
    if band == "High":
        return "free add-on pack for 2 months"
    return "no retention offer"


def _offer_of(action):
    """Which of the four offers does this action text mean?"""
    a = action.lower()
    if "auto-renew setup call" in a:
        return "auto-renew setup call and 7 day grace extension"
    if "15 percent" in a:
        return "loyalty discount of 15 percent"
    if "free add-on pack" in a:
        return "free add-on pack for 2 months"
    if "no retention offer" in a:
        return "no retention offer"
    return "unknown"


def read_facts(con, sid):
    """Tenure and failed count via SQL, plus the full feature row."""
    tenure, n_failed = con.execute(
        """SELECT s.tenure_months,
                  COALESCE(SUM(CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END), 0) AS n_failed_6m
           FROM subscribers s
           LEFT JOIN recharges r ON r.subscriber_id = s.subscriber_id AND r.recharge_date <= ?
           WHERE s.subscriber_id = ?
           GROUP BY s.subscriber_id""", (SNAPSHOT.strftime("%Y-%m-%d"), sid)).fetchone()
    sub = pd.read_sql("SELECT * FROM subscribers WHERE subscriber_id = ?", con, params=(sid,))
    rech = pd.read_sql("SELECT * FROM recharges WHERE subscriber_id = ?", con, params=(sid,))
    row = build_model_table(sub.replace({None: np.nan}), rech).replace({None: np.nan})
    assert int(row["n_failed_6m"].iloc[0]) == int(n_failed), "SQL and feature function disagree on n_failed_6m"
    return int(tenure), int(n_failed), row


def build_brief(subscriber_id):
    """Build and validate the brief for one subscriber. Returns (facts, brief, attempts)."""
    global _model, _priority, _segments
    _model = _model or joblib.load(os.path.join("outputs", "churn_model.joblib"))
    _priority = _priority if _priority is not None else pd.read_csv(os.path.join("outputs", "retention_priority.csv")).set_index("subscriber_id")
    _segments = _segments if _segments is not None else pd.read_csv(os.path.join("outputs", "segments.csv")).set_index("subscriber_id")

    with sqlite3.connect(DB) as con:
        tenure, n_failed, row = read_facts(con, subscriber_id)
    p_file = float(_priority.loc[subscriber_id, "churn_probability"])
    p_model = float(_model.predict_proba(row[FEATURES])[:, 1][0])
    assert round(p_file, 4) == round(p_model, 4), f"{subscriber_id}: file {p_file:.6f} vs re-scored {p_model:.6f}"
    band = risk_band(p_file)
    segment = _segments.loc[subscriber_id, "segment_name"]

    chunks = retrieve(f"retention offer for a {band} risk subscriber with {tenure} months tenure and {n_failed} failed recharges", 3)
    facts = {"subscriber_id": subscriber_id, "risk_band": band, "tenure_months": int(tenure),
             "failed_recharges_6m": int(n_failed), "segment": segment}
    user = ("FACTS:\n" + "\n".join(f"{k}: {v}" for k, v in facts.items())
            + "\n\nPOLICY CONTEXT:\n" + format_context(chunks))
    history = [SystemMessage(content=SYSTEM), HumanMessage(content=user)]

    brief, attempts = None, 0
    for attempt in range(MAX_RETRIES + 1):
        attempts = attempt + 1
        reply = lc_llm(history)
        try:
            cand = PARSER.parse(reply)
            problems = []
            if cand.subscriber_id != subscriber_id:
                problems.append(f"subscriber_id must be {subscriber_id}")
            if cand.risk_band != band:
                problems.append(f"risk_band must be {band}")
            if cand.policy_source not in POLICY_FILES:
                problems.append(f"policy_source must be one of {sorted(POLICY_FILES)}")
            if problems:
                raise OutputParserException("; ".join(problems), llm_output=reply)
            brief = cand
            break
        except OutputParserException as e:
            history = history + [AIMessage(content=reply), HumanMessage(content=f"VALIDATION ERROR: {e}")]
    facts.update({"churn_probability": round(p_file, 4), "rescored_probability": round(p_model, 4),
                  "retrieved_sources": [c["source"] for c in chunks]})
    return facts, brief, attempts


def main():
    """Write and check briefs for the priority list."""
    priority = pd.read_csv(os.path.join("outputs", "retention_priority.csv"))
    mock_llm.reset()
    reset_stats()
    rows, records = [], []
    for sid in priority["subscriber_id"]:
        facts, brief, attempts = build_brief(sid)
        exp = expected_offer(facts["risk_band"], facts["tenure_months"], facts["failed_recharges_6m"])
        got = _offer_of(brief.recommended_action) if brief else "manual_review"
        follows = brief is not None and got == exp and brief.policy_source == "retention_offers_policy.txt"
        records.append({"facts": facts, "status": "valid" if brief else "manual_review", "attempts": attempts,
                        "brief": json.loads(brief.model_dump_json()) if brief else None, "follows_rule": follows})
        rows.append({"subscriber_id": sid, "p(churn)": facts["churn_probability"], "band": facts["risk_band"],
                     "tenure": facts["tenure_months"], "failed 6m": facts["failed_recharges_6m"], "segment": facts["segment"],
                     "rule says": exp, "brief says": brief.recommended_action if brief else "-",
                     "source": brief.policy_source if brief else "-", "follows rule": follows})
    with open(os.path.join("outputs", "retention_briefs.jsonl"), "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    rep("### D5. Retention briefs")
    rep()
    rep.table(pd.DataFrame(rows))
    valid = [r for r in records if r["brief"]]
    rep(f"- valid briefs: {len(valid)} of {len(records)} (all re-scored probabilities agree with the file to 4 decimals); "
        f"consistent and rule-following: {sum(r['follows_rule'] for r in records)} of {len(records)}")
    rep(f"- per risk_band: " + ", ".join(f"{k} {v}" for k, v in Counter(r["facts"]["risk_band"] for r in records).most_common()))
    rep(f"- per recommended action: " + "; ".join(f"'{k}' {v}" for k, v in Counter(r["brief"]["recommended_action"] for r in valid).most_common()))
    rep(f"- rate-limited responses recovered: {STATS['recovered']}")
    rep()
    rep.save()


if __name__ == "__main__":
    main()
