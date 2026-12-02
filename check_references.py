"""Compare the outputs with the brief's reference numbers. Run after all scripts."""
import json
import os
import sqlite3
import sys

import joblib
import pandas as pd
from sklearn.metrics import f1_score, recall_score

from features import FEATURES, build_model_table
from sklearn.model_selection import train_test_split

results = []


def check(name, actual, expected=None, ok=None):
    """Print PASS/FAIL for one check."""
    passed = (actual == expected) if ok is None else bool(ok)
    results.append(passed)
    exp = "" if expected is None else f" (expected {expected})"
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {actual}{exp}")


def part_a():
    """Clean tables, database and SQL query checkpoints."""
    print("\n--- Part A")
    raw = pd.read_csv("data/raw/subscribers.csv")
    check("raw subscriber rows", len(raw), 2415)
    s = pd.read_csv("data/clean/subscribers.csv")
    r = pd.read_csv("data/clean/recharges.csv")
    check("clean subscribers", len(s), 2400)
    check("city counts", s["city"].value_counts().to_dict(),
          {"Mumbai": 524, "Delhi": 436, "Chennai": 391, "Bengaluru": 386, "Hyderabad": 262, "Pune": 245, "Kolkata": 156})
    check("auto_renew No / Yes", (int((s["auto_renew"] == "No").sum()), int((s["auto_renew"] == "Yes").sum())), (1355, 1045))
    check("missing age / payment_mode", (int(s["age"].isna().sum()), int(s["payment_mode"].isna().sum())), (104, 114))
    check("churned", int(s["churned"].sum()), 514)
    check("clean recharges", len(r), 12985)
    check("status counts", r["status"].value_counts().to_dict(), {"success": 11442, "failed": 1422, "pending": 121})
    check("total successful amount", int(r.loc[r["status"] == "success", "amount_inr"].sum()), 6457573)
    check("plans.csv copied", len(pd.read_csv("data/clean/plans.csv")), 6)
    con = sqlite3.connect("data/tataplay.db")
    q = open("sql/queries.sql", encoding="utf-8").read()
    import re
    parts = re.split(r"^-- name:\s*(\S+)\s*$", q, flags=re.M)
    qs = {parts[i]: parts[i + 1] for i in range(1, len(parts), 2)}
    q1 = pd.read_sql(qs["q1_revenue_by_plan"], con)
    check("Q1 Premium row", tuple(q1.iloc[0][["plan_name", "revenue_inr", "avg_recharge_inr", "subscribers"]]), ("Premium", 1471199, 860.35, 339))
    q2 = pd.read_sql(qs["q2_never_recharged"], con)
    check("Q2 never recharged / tenure 0", (len(q2), int((q2["tenure_months"] == 0).sum())), (76, 68))
    q3 = pd.read_sql(qs["q3_rank_within_city"], con)
    check("Q3 RANK()=1 per city", q3[q3["rnk"] == 1].groupby("city").size().to_dict(),
          {"Bengaluru": 10, "Chennai": 10, "Delhi": 5, "Hyderabad": 5, "Kolkata": 2, "Mumbai": 6, "Pune": 4})
    q4 = pd.read_sql(qs["q4_running_total"], con)
    check("Q4 rows / final running total", (len(q4), int(q4["running_total"].iloc[-1])), (5, 2490))
    con.close()


def part_b():
    """Split sizes, saved model and the three test-set bars."""
    print("\n--- Part B")
    s = pd.read_csv("data/clean/subscribers.csv")
    t = build_model_table(s, pd.read_csv("data/clean/recharges.csv"))
    check("recency_days missing", int(t["recency_days"].isna().sum()), 76)
    X_rest, X_test, y_rest, y_test = train_test_split(t, t["churned"], test_size=0.2, stratify=t["churned"], random_state=42)
    X_tr, X_val, y_tr, y_val = train_test_split(X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=42)
    check("train/val/test rows", (len(X_tr), len(X_val), len(X_test)), (1440, 480, 480))
    model = joblib.load("outputs/churn_model.joblib")
    meta = json.load(open("outputs/churn_model_meta.json"))
    pred = (model.predict_proba(X_test[FEATURES])[:, 1] >= meta["threshold"]).astype(int)
    fn = int(((pred == 0) & (y_test == 1)).sum())
    fp = int(((pred == 1) & (y_test == 0)).sum())
    cost = 1200 * fn + 300 * fp
    check(f"test cost <= 74,160 (model {meta['model']}, threshold {meta['threshold']})", cost, ok=cost <= 74160)
    check("test recall >= 0.55", round(recall_score(y_test, pred), 3), ok=recall_score(y_test, pred) >= 0.55)
    check("test F1 >= 0.50", round(f1_score(y_test, pred), 3), ok=f1_score(y_test, pred) >= 0.50)
    ts = pd.read_csv("outputs/test_scores.csv")
    check("test_scores.csv shape / columns", (len(ts), list(ts.columns)), (480, ["subscriber_id", "churn_probability", "churned"]))


def part_c():
    """Segments and the revenue-at-risk list."""
    print("\n--- Part C")
    seg = pd.read_csv("outputs/segments.csv")
    check("segments.csv rows / columns", (len(seg), list(seg.columns)), (2400, ["subscriber_id", "segment_id", "segment_name"]))
    check("segment sizes (K=4)", sorted(seg["segment_id"].value_counts().tolist()), [480, 543, 593, 784])
    pr = pd.read_csv("outputs/retention_priority.csv")
    check("retention_priority.csv rows", len(pr), 15)
    check("priority list churned (>= 9)", int(pr["churned"].sum()), ok=pr["churned"].sum() >= 9)


def part_d():
    """Classifier, extraction, RAG and retention-brief checkpoints."""
    print("\n--- Part D")
    tc = pd.read_csv("outputs/ticket_classification.csv")
    check("classified tickets", len(tc), 146)
    check("zero-shot correct", int((tc["zero_shot"] == tc["true_category"]).sum()), 123)
    check("few-shot correct", int((tc["few_shot"] == tc["true_category"]).sum()), 142)
    ex = [json.loads(l) for l in open("outputs/ticket_extractions.jsonl", encoding="utf-8")]
    first = sum(e["status"] == "valid" and e["attempts"] == 1 for e in ex)
    retry = sum(e["status"] == "valid" and e["attempts"] == 2 for e in ex)
    manual = sum(e["status"] == "manual_review" for e in ex)
    check("extraction first / retry / manual_review", (first, retry, manual), (118, 28, 4))
    recs = [e["record"] for e in ex if e["record"]]
    check("wants_refund true / null subscriber_id", (sum(r["wants_refund"] for r in recs), sum(r["subscriber_id"] is None for r in recs)), (31, 75))
    rag = pd.read_csv("outputs/rag_eval.csv", keep_default_na=False)
    ev = pd.read_csv("data/raw/policy_eval.csv", keep_default_na=False)
    ans = ev["expected_file"] != ""
    facts_ok = sum(f in " ".join(g.split()) for f, g, a in zip(ev["expected_fact"], rag["grounded_answer"], ans) if a)
    fallback = sum(g == "I don't have enough information to answer that." for g, a in zip(rag["grounded_answer"], ans) if not a)
    check("grounded answers with fact / fallbacks", (facts_ok, fallback), (12, 4))
    check("top-1 file correct", int((rag["top1_source"][ans] == rag["expected_file"][ans]).sum()), 12)
    check("ungrounded answers all identical", rag["ungrounded_answer"].nunique(), 1)
    br = [json.loads(l) for l in open("outputs/retention_briefs.jsonl", encoding="utf-8")]
    check("retention briefs valid and following the rule", sum(b["status"] == "valid" and b["follows_rule"] for b in br), 15)
    check("every brief cites retention_offers_policy.txt",
          all(b["brief"]["policy_source"] == "retention_offers_policy.txt" for b in br), True)


def main():
    """Run all checks; exit 1 if any fail."""
    required = ["generate_data.py", "mock_llm.py", "requirements.txt", ".gitignore", "README.md", "data/clean/subscribers.csv",
                "data/clean/recharges.csv", "data/clean/plans.csv", "data/tataplay.db", "sql/queries.sql",
                "outputs/churn_model.joblib", "outputs/test_scores.csv", "outputs/segments.csv", "outputs/retention_priority.csv",
                "outputs/ticket_classification.csv", "outputs/ticket_extractions.jsonl", "outputs/rag_eval.csv",
                "outputs/retention_briefs.jsonl", "llm_client.py", "copilot.py"]
    print("--- Required paths")
    missing = [p for p in required if not os.path.exists(p)]
    check("all required paths exist", missing or "all present", ok=not missing)
    for part in (part_a, part_b, part_c, part_d):
        part()
    print(f"\n{sum(results)} of {len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
