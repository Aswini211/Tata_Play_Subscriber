"""Part A: audit and clean the raw CSVs, load them into SQLite and run the SQL queries.

Missing values are left as they are here; Part B imputes them after the split.
"""
import os
import re
import sqlite3

import pandas as pd

RAW, CLEAN, DB = os.path.join("data", "raw"), os.path.join("data", "clean"), os.path.join("data", "tataplay.db")
REPORT = os.path.join("outputs", "reports", "part_a.md")
SQL_FILE = os.path.join("sql", "queries.sql")

CITY_MAP = {"bangalore": "Bengaluru", "bengaluru": "Bengaluru", "bombay": "Mumbai", "mumbai": "Mumbai",
            "madras": "Chennai", "chennai": "Chennai", "calcutta": "Kolkata", "kolkata": "Kolkata",
            "new delhi": "Delhi", "delhi": "Delhi", "hyd": "Hyderabad", "hyderabad": "Hyderabad", "pune": "Pune"}
AUTO_MAP = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}

lines = []


def out(text=""):
    """Print and save a line for the report."""
    print(text)
    lines.append(text)


def _plain_md(df, index=False):
    """DataFrame -> markdown table."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in d.iterrows():
        rows.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.values) + " |")
    return "\n".join(rows)


def is_plain_number(s):
    """True for values like '499', False for 'INR 499'."""
    return isinstance(s, str) and re.fullmatch(r"-?\d+(\.\d+)?", s.strip()) is not None


def profile(df, name):
    """Shape, dtypes and missing values per column."""
    out(f"**{name}** shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    out()
    prof = pd.DataFrame({"column": df.columns, "dtype": [str(t) for t in df.dtypes],
                         "missing": df.isna().sum().values,
                         "missing_pct": (df.isna().mean().values * 100).round(2)})
    out(_plain_md(prof))
    out()


# A2: audit
def audit(subs_raw, rech_raw):
    """Print the audit numbers for the two raw files."""
    out("### A2. Audit of the raw tables")
    out()
    profile(subs_raw, "subscribers.csv")
    profile(rech_raw, "recharges.csv")
    age_num = pd.to_numeric(subs_raw["age"], errors="coerce")
    known_ids = set(subs_raw["subscriber_id"])
    figures = [
        ("subscribers", "rows", len(subs_raw)),
        ("subscribers", "exact duplicate rows", int(subs_raw.duplicated().sum())),
        ("subscribers", "distinct subscriber_id", subs_raw["subscriber_id"].nunique()),
        ("subscribers", "blank age", int(subs_raw["age"].isna().sum())),
        ("subscribers", "age values outside 10-100", int(((age_num < 10) | (age_num > 100)).sum())),
        ("subscribers", "blank payment_mode", int(subs_raw["payment_mode"].isna().sum())),
        ("subscribers", "distinct raw city spellings", subs_raw["city"].nunique()),
        ("subscribers", "distinct raw auto_renew spellings", subs_raw["auto_renew"].nunique()),
        ("subscribers", "blank next_cycle_recharge_inr", int(subs_raw["next_cycle_recharge_inr"].isna().sum())),
        ("recharges", "rows", len(rech_raw)),
        ("recharges", "exact duplicate rows", int(rech_raw.duplicated().sum())),
        ("recharges", "distinct recharge_id", rech_raw["recharge_id"].nunique()),
        ("recharges", "amount_inr values that are not plain numbers", int((~rech_raw["amount_inr"].map(is_plain_number)).sum())),
        ("recharges", "distinct raw status spellings", rech_raw["status"].nunique()),
        ("recharges", "rows whose subscriber_id is not in subscribers.csv", int((~rech_raw["subscriber_id"].isin(known_ids)).sum())),
    ]
    out(_plain_md(pd.DataFrame(figures, columns=["table", "figure", "value"])))
    out()
    out(f"Raw city spellings: {sorted(subs_raw['city'].unique().tolist())}")
    out()
    out(f"Raw auto_renew spellings: {sorted(subs_raw['auto_renew'].unique().tolist())}; "
        f"raw status spellings: {sorted(rech_raw['status'].unique().tolist())}")
    out()


# A3 / A4: cleaning
def clean_subscribers(subs_raw):
    """Drop duplicates, fix city and auto_renew spellings, blank out impossible ages."""
    out("### A3. Cleaning subscribers")
    out()
    rules = []
    s = subs_raw.drop_duplicates().reset_index(drop=True)
    rules.append(("drop exact duplicate rows", len(subs_raw) - len(s), f"{len(s):,} rows remain"))

    key = s["city"].str.strip().str.lower()
    unknown = sorted(set(key) - set(CITY_MAP))
    assert not unknown, f"unmapped city spellings: {unknown}"
    new_city = key.map(CITY_MAP)
    rules.append(("city: trim, ignore case, map aliases (Bangalore->Bengaluru, Bombay->Mumbai, Madras->Chennai, "
                  "Calcutta->Kolkata, New Delhi->Delhi, Hyd->Hyderabad)", int((new_city != s["city"]).sum()), "7 cities remain"))
    s["city"] = new_city

    new_auto = s["auto_renew"].str.strip().str.lower().map(AUTO_MAP)
    assert new_auto.notna().all()
    rules.append(("auto_renew: Y / yes -> Yes, N / no -> No", int((new_auto != s["auto_renew"]).sum()), "values Yes / No"))
    s["auto_renew"] = new_auto

    age = pd.to_numeric(s["age"], errors="coerce")
    bad = (age < 10) | (age > 100)
    rules.append(("age outside 10-100 -> missing (not imputed)", int(bad.sum()), f"{int(age.isna().sum() + bad.sum())} missing ages"))
    s["age"] = age.mask(bad).astype("Int64")

    out(_plain_md(pd.DataFrame(rules, columns=["rule", "values / rows changed", "result"])))
    out()
    cities = s["city"].value_counts()
    out("City counts: " + ", ".join(f"{c} {n:,}" for c, n in cities.items()))
    ar = s["auto_renew"].value_counts()
    out()
    out(f"auto_renew: No {ar['No']:,} / Yes {ar['Yes']:,}; missing age {int(s['age'].isna().sum())}; "
        f"missing payment_mode {int(s['payment_mode'].isna().sum())}; "
        f"churned {int(s['churned'].sum())} of {len(s):,} ({s['churned'].mean() * 100:.2f}%)")
    out()
    return s


def clean_recharges(rech_raw, subs):
    """Drop duplicates and unknown subscribers, fix status, amounts and dates."""
    out("### A4. Cleaning recharges")
    out()
    rules = []
    r = rech_raw.drop_duplicates().reset_index(drop=True)
    rules.append(("drop exact duplicate rows", len(rech_raw) - len(r), f"{len(r):,} rows remain"))

    orphan = ~r["subscriber_id"].isin(subs["subscriber_id"])
    n_before = len(r)
    r = r[~orphan].reset_index(drop=True)
    rules.append(("drop rows whose subscriber_id is not a known subscriber", n_before - len(r), f"{len(r):,} rows remain"))

    new_status = r["status"].str.strip().str.lower()
    rules.append(("status: lower-case (SUCCESS / Success -> success, FAILED -> failed)", int((new_status != r["status"]).sum()),
                  "success / failed / pending"))
    r["status"] = new_status

    amt = pd.to_numeric(r["amount_inr"], errors="coerce")
    bad = amt.isna()
    monthly = r["subscriber_id"].map(subs.set_index("subscriber_id")["monthly_recharge_inr"])
    rules.append(("amount_inr: text such as 'INR 498' rebuilt as the subscriber's monthly_recharge_inr", int(bad.sum()),
                  "all amounts numeric"))
    r["amount_inr"] = amt.where(~bad, monthly).astype(int)

    r["recharge_date"] = pd.to_datetime(r["recharge_date"], format="%Y-%m-%d")
    rules.append(("recharge_date: parsed as a date (ISO YYYY-MM-DD)", 0, f"{r['recharge_date'].min().date()} to {r['recharge_date'].max().date()}"))

    out(_plain_md(pd.DataFrame(rules, columns=["rule", "values / rows changed", "result"])))
    out()
    st = r["status"].value_counts()
    total = int(r.loc[r["status"] == "success", "amount_inr"].sum())
    out(f"status: success {st['success']:,}, failed {st['failed']:,}, pending {st['pending']:,}; "
        f"total successful recharge amount INR {total:,}")
    out()
    return r


# A5: SQLite
def load_queries(path=SQL_FILE):
    """Read queries.sql into {name: sql} using the '-- name:' lines."""
    text = open(path, encoding="utf-8").read()
    parts = re.split(r"^-- name:\s*(\S+)\s*$", text, flags=re.M)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


def store_and_query(subs, rech, plans):
    """Write the clean tables to tataplay.db and run the four queries."""
    con = sqlite3.connect(DB)
    subs.to_sql("subscribers", con, index=False, if_exists="replace")
    r = rech.copy()
    r["recharge_date"] = r["recharge_date"].dt.strftime("%Y-%m-%d")  # store as text so SQLite sorts it right
    r.to_sql("recharges", con, index=False, if_exists="replace")
    plans.to_sql("plans", con, index=False, if_exists="replace")
    q = load_queries()

    out("### A5. SQLite queries")
    out()
    out(f"SQLite version {sqlite3.sqlite_version}; tables: " +
        ", ".join(f"{t} ({con.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]:,} rows)" for t in ("subscribers", "recharges", "plans")))
    out()

    q1 = pd.read_sql(q["q1_revenue_by_plan"], con)
    out("**Q1 - revenue by plan** (successful recharges only)")
    out()
    out(_plain_md(q1))
    out()
    succ = rech[rech["status"] == "success"].merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id").merge(plans, on="plan_id")
    g = succ.groupby("plan_name").agg(revenue_inr=("amount_inr", "sum"), avg=("amount_inr", "mean"), subscribers=("subscriber_id", "nunique"))
    top = q1.iloc[0]
    pg = g.loc[top["plan_name"]]
    match = int(pg["revenue_inr"]) == int(top["revenue_inr"]) and round(pg["avg"], 2) == top["avg_recharge_inr"] and int(pg["subscribers"]) == int(top["subscribers"])
    out(f"pandas groupby check for {top['plan_name']}: revenue {int(pg['revenue_inr']):,}, avg {pg['avg']:.2f}, "
        f"subscribers {int(pg['subscribers'])} -> matches SQL: {match}")
    out()
    assert match

    q2 = pd.read_sql(q["q2_never_recharged"], con)
    out(f"**Q2 - never successfully recharged:** {len(q2)} subscribers, of whom {int((q2['tenure_months'] == 0).sum())} have tenure_months = 0.")
    out()

    q3 = pd.read_sql(q["q3_rank_within_city"], con)
    summary = q3.groupby("city").agg(rank_1=("rnk", lambda x: int((x == 1).sum())),
                                     dense_rank_1=("dense_rnk", lambda x: int((x == 1).sum())),
                                     row_number_1=("row_num", lambda x: int((x == 1).sum())))
    out("**Q3 - subscribers holding rank 1 per city**")
    out()
    out(_plain_md(summary, index=True))
    out()
    out("Kolkata, first four rows:")
    out()
    out(_plain_md(q3[q3["city"] == "Kolkata"].head(4)))
    out()

    q4 = pd.read_sql(q["q4_running_total"], con)
    out(f"**Q4 - running total for TP00010:** {len(q4)} rows, ending at {int(q4['running_total'].iloc[-1]):,}")
    out()
    out(_plain_md(q4))
    out()
    con.close()


def main():
    """Run Part A."""
    os.makedirs(CLEAN, exist_ok=True)
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    subs_raw = pd.read_csv(os.path.join(RAW, "subscribers.csv"))
    rech_raw = pd.read_csv(os.path.join(RAW, "recharges.csv"), dtype={"amount_inr": str})
    plans = pd.read_csv(os.path.join(RAW, "plans.csv"))

    audit(subs_raw, rech_raw)
    subs = clean_subscribers(subs_raw)
    rech = clean_recharges(rech_raw, subs)

    subs.to_csv(os.path.join(CLEAN, "subscribers.csv"), index=False)
    rech.to_csv(os.path.join(CLEAN, "recharges.csv"), index=False, date_format="%Y-%m-%d")
    plans.to_csv(os.path.join(CLEAN, "plans.csv"), index=False)

    store_and_query(subs, rech, plans)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"part A done: wrote data/clean/*.csv, {DB}, {REPORT}")


if __name__ == "__main__":
    main()
