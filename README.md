# Tata Play Subscriber Retention & Support Copilot

## Overview

An internal Copilot for the (fictional) Tata Play retention and support desks, built as one repository in four connected Parts:

| Part | What it does | Main outputs |
|---|---|---|
| A. Data Foundation | Audits the raw subscriber and recharge exports, cleans them in pandas, stores them in SQLite and answers four business questions in SQL | `data/clean/*.csv`, `data/tataplay.db`, `sql/queries.sql` |
| B. Churn Prediction | Predicts which subscribers cancel in April 2026, without leakage, with a cost-based alert threshold | `outputs/churn_model.joblib`, `outputs/test_scores.csv` |
| C. Segments & Revenue at Risk | K-means segments, a Ridge/Lasso next-cycle spend model, and a ranked revenue-at-risk list | `outputs/segments.csv`, `outputs/retention_priority.csv` |
| D. Support Copilot | LLM client, ticket classifier, validated ticket extraction, a RAG policy assistant and retention-brief writer | `outputs/ticket_*.{csv,jsonl}`, `outputs/rag_eval.csv`, `outputs/retention_briefs.jsonl` |

All data is synthetic and produced by `generate_data.py`; all language-model calls go through the offline `mock_llm.py`. Both supplied files are committed unmodified. Money is in INR.

Environment used for every number below: Python 3.11.9, SQLite 3.45.1, pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9, joblib 1.6.0 (full list in `requirements.txt`).

## Reproduce

Run from the repository root (Python 3.11 or 3.12).

1. `python -m venv .venv`
2. Activate it: `source .venv/bin/activate` (macOS/Linux) or `.venv\Scripts\activate` (Windows)
3. `pip install -r requirements.txt`
4. `python generate_data.py` (last line: `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`)
5. `python part_a.py`
6. `python part_b.py` (about 1 minute; runs both grid searches)
7. `python part_c.py`
8. `python part_d1_client.py`
9. `python part_d2_classify.py`
10. `python part_d3_extract.py`
11. `python part_d4_rag.py` (the first run downloads the ~80 MB all-MiniLM-L6-v2 ONNX model once; it is cached afterwards)
12. `python copilot.py`
13. `python check_references.py` (optional self-check: compares the produced files with the brief's checkpoints and prints PASS / FAIL for each; 35 of 35 pass)

Each script also writes its report to `outputs/reports/`.

## Part A

### A1. Setup

A Python 3.11 virtual environment holds the allowed libraries at the reference versions. `requirements.txt` comes from `pip freeze`, and `.gitignore` lists `.env`, `.venv/`, `venv/` and `__pycache__/`. `python generate_data.py` prints exactly `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`.

### A2. Audit of the raw tables

**subscribers.csv**: 2,415 rows x 17 columns

| column | dtype | missing | missing % |
|---|---|---|---|
| subscriber_id | str | 0 | 0.00 |
| city | str | 0 | 0.00 |
| plan_id | str | 0 | 0.00 |
| tenure_months | int64 | 0 | 0.00 |
| age | float64 | 99 | 4.10 |
| payment_mode | str | 116 | 4.80 |
| auto_renew | str | 0 | 0.00 |
| add_on_count | int64 | 0 | 0.00 |
| monthly_recharge_inr | int64 | 0 | 0.00 |
| hours_watched_per_week | float64 | 0 | 0.00 |
| hd_hours_per_week | float64 | 0 | 0.00 |
| sports_hours_per_week | float64 | 0 | 0.00 |
| channels_watched | int64 | 0 | 0.00 |
| support_calls_90d | int64 | 0 | 0.00 |
| closure_request_logged | str | 0 | 0.00 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0.00 |

**recharges.csv**: 13,055 rows x 6 columns (`amount_inr` is read as text on purpose, so that values such as `INR 498` can be counted)

| column | dtype | missing | missing % |
|---|---|---|---|
| recharge_id | str | 0 | 0.00 |
| subscriber_id | str | 0 | 0.00 |
| recharge_date | str | 0 | 0.00 |
| amount_inr | str | 0 | 0.00 |
| status | str | 0 | 0.00 |
| channel | str | 0 | 0.00 |

| table | figure | value |
|---|---|---|
| subscribers | rows | 2,415 |
| subscribers | exact duplicate rows | 15 |
| subscribers | distinct `subscriber_id` | 2,400 |
| subscribers | blank `age` | 99 |
| subscribers | `age` values outside 10–100 | 6 |
| subscribers | blank `payment_mode` | 116 |
| subscribers | distinct raw `city` spellings | 22 |
| subscribers | distinct raw `auto_renew` spellings | 6 (`Y`, `Yes`, `yes`, `N`, `No`, `no`) |
| subscribers | blank `next_cycle_recharge_inr` | 516 |
| recharges | rows | 13,055 |
| recharges | exact duplicate rows | 60 |
| recharges | distinct `recharge_id` | 12,995 |
| recharges | `amount_inr` values that are not plain numbers | 366 (for example `INR 498`) |
| recharges | distinct raw `status` spellings | 6 (`success`, `SUCCESS`, `Success`, `failed`, `FAILED`, `pending`) |
| recharges | rows whose `subscriber_id` is not in subscribers.csv | 10 |

### A3. Cleaning subscribers: rules and their effect

| rule | values / rows changed | result |
|---|---|---|
| Drop exact duplicate rows | 15 rows | 2,400 rows remain |
| `city`: trim spaces, ignore case, map Bangalore→Bengaluru, Bombay→Mumbai, Madras→Chennai, Calcutta→Kolkata, New Delhi→Delhi, Hyd→Hyderabad | 892 values | exactly 7 cities |
| `auto_renew`: `Y`/`yes`→`Yes`, `N`/`no`→`No` | 695 values | `Yes` / `No` |
| `age` outside 10–100 → missing | 6 values | 104 missing ages |

Result: Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156. `auto_renew` is No 1,355 and Yes 1,045. 104 ages and 114 payment modes are still missing. 514 of 2,400 subscribers churned (21.42%).

### A4. Cleaning recharges: rules and their effect

| rule | values / rows changed | result |
|---|---|---|
| Drop exact duplicate rows | 60 rows | 12,995 rows |
| Drop rows whose subscriber does not exist | 10 rows | 12,985 rows |
| Lower-case `status` | 5,099 values | `success` / `failed` / `pending` |
| Convert `amount_inr` to a number; text that cannot be converted (e.g. `INR 498`) is rebuilt as that subscriber's `monthly_recharge_inr` | 364 values | every amount is an integer |
| Parse `recharge_date` as a date | all rows (none failed) | 2025-10-01 to 2026-03-28 |
| `plans.csv` | copied unchanged | 6 plans |

Result: 11,442 success, 1,422 failed and 121 pending. The total successful recharge amount is INR 6,457,573. The clean tables are in `data/clean/subscribers.csv`, `data/clean/recharges.csv` and `data/clean/plans.csv`.

The raw audit counts 366 non-numeric amounts, but only 364 are rebuilt. The other 2 sit on rows that were removed as exact duplicates.

**No missing value was filled in Part A.** Missing `age` and `payment_mode` and blank `next_cycle_recharge_inr` are all left as missing. If the medians or most-frequent values were computed here, on all 2,400 subscribers, the test rows of Part B would shape the values used to fill training rows, and that is leakage. Imputation therefore happens inside the Part B pipeline, fitted on the training rows only, after the split.

### A5. SQLite store and queries

The three clean tables are written to `data/tataplay.db` (tables `subscribers`, `recharges`, `plans`) with `DataFrame.to_sql`. `part_a.py` reads the four queries from `sql/queries.sql` and runs them. Every query uses successful recharges only.

**Q1: revenue by plan** (INNER JOIN of recharges, subscribers and plans)

| plan_name | revenue (INR) | avg recharge (INR) | distinct subscribers |
|---|---|---|---|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

A pandas `groupby` on the clean tables reproduces the Premium row exactly (1,471,199 / 860.35 / 339).

**Q2: subscribers who never recharged successfully.** 76 subscribers, 68 of them with `tenure_months = 0`. An INNER JOIN keeps only subscribers that have at least one matching successful recharge row, so these 76 would drop out of the result without any error. Every per-subscriber count or average would then quietly describe only the active base and miss the brand-new and failing accounts that most need attention.

**Q3: ranking within a city.** Subscribers holding rank 1:

| city | RANK() = 1 | DENSE_RANK() = 1 | ROW_NUMBER() = 1 |
|---|---|---|---|
| Bengaluru | 10 | 10 | 1 |
| Chennai | 10 | 10 | 1 |
| Delhi | 5 | 5 | 1 |
| Hyderabad | 5 | 5 | 1 |
| Kolkata | 2 | 2 | 1 |
| Mumbai | 6 | 6 | 1 |
| Pune | 4 | 4 | 1 |

Kolkata, first four rows:

| subscriber_id | total (INR) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---|---|---|---|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For "the top spender per city" use `RANK() = 1`. It keeps every subscriber tied for the highest total. `ROW_NUMBER()` picks one tied subscriber arbitrarily (here by ID) and silently drops TP00917, who spent exactly as much. `DENSE_RANK()` matches RANK only at position 1. For any "top N" list it counts tied groups instead of people, so it returns more than N subscribers and hides the gap that RANK shows (3 after two people tied at 1).

**Q4: running total for TP00010.** 5 rows, and the running total ends at INR 2,490.

| recharge_id | recharge_date | amount (INR) | running total (INR) |
|---|---|---|---|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

## Part B

Code: `part_b.py` for training and evaluation, and `features.py` for feature building (shared with `copilot.py`).

### B1. Framing

| question | answer |
|---|---|
| What decision does the prediction drive? | Which subscribers the retention desk contacts with a retention offer before the April 2026 cycle. |
| Who acts, and what do they do differently? | The retention desk works a ranked alert list. Flagged subscribers get a call and an offer from the retention policy. Everyone else gets no contact, which saves offer cost. |
| Exact target column | `churned` (1 = cancelled in April 2026, 0 = stayed) |
| Number, category or absent? | A category: binary classification. |
| What does a wrong prediction cost? | A missed churner (false negative) costs INR 1,200 in lost revenue. A retention deal offered to someone who would have stayed (false positive) costs INR 300. |

Class balance: 514 of 2,400 subscribers churned (21.42%) and 1,886 stayed (78.58%).

### B2. Modelling table, split and leakage

Three recharge features are computed from the clean recharges as of 2026-03-31: `n_success_6m`, `n_failed_6m` and `recency_days`. Subscribers without recharge rows get 0 for both counts. `recency_days` is missing for 76 subscribers, the same 76 that Part A's Q2 finds. That gives 12 numeric and 4 categorical features.

| set | rows | churners |
|---|---|---|
| train | 1,440 | 308 |
| validation | 480 | 103 |
| test | 480 | 103 |

The **training** set fits every preprocessing step and model. The **validation** set compares models and chooses the alert threshold. The **test** set is touched only once, at the very end, to report the final numbers of models that are already fixed.

**Leakage.** Two columns do not exist at prediction time (31 March 2026), according to the data dictionary's *Known when* column. `closure_request_logged` is recorded while the subscriber is leaving, inside the April label window. `next_cycle_recharge_inr` is known only after the next cycle completes, and it is blank exactly for those who left. A `RandomForestClassifier(n_estimators=100, random_state=42)` shows the damage on the validation set:

| random forest | val accuracy | val churn F1 |
|---|---|---|
| with the two leakage columns | 0.983 | 0.961 |
| without them | 0.823 | 0.514 |

The leaky score comes from reading the answer, not from predicting it: on 31 March nobody has logged a closure request or a next-cycle recharge yet. A model that leans on these columns would see them empty or uninformative in production, and its real accuracy would fall to well below what the honest model shows. Both columns are left out of every other model in this project.

### B3. Preprocessing without leakage

One `ColumnTransformer` does all preprocessing. Numeric columns get a median `SimpleImputer` followed by `StandardScaler`. Categorical columns get a most-frequent `SimpleImputer` followed by `OneHotEncoder(handle_unknown="ignore")`. It sits inside every model `Pipeline` and is fitted on the training rows only.

| figure | value |
|---|---|
| output columns | 31 (12 numeric + 7 city + 6 plan + 4 payment mode + 2 auto-renew) |
| median age learned by the imputer | 38.0 |
| mean `tenure_months` learned by the scaler (training rows) | 22.65 |
| mean `tenure_months` on all 2,400 subscribers | 22.46 |
| missing values after the transform (train / val / test) | none (checked in code) |

The two means differ because the scaler only ever saw the 1,440 training rows. That is the intended behaviour: validation and test rows are transformed with statistics they did not help compute.

### B4. Baseline, simple models and overfitting (validation set)

| model | train accuracy | val accuracy | val precision | val recall | val churn F1 |
|---|---|---|---|---|---|
| majority baseline (always "stays") | 0.786 | 0.785 | 0.000 | 0.000 | 0.000 |
| logistic regression (max_iter=1000) | 0.833 | 0.833 | 0.646 | 0.495 | 0.560 |
| decision tree (unrestricted) | 1.000 | 0.750 | 0.429 | 0.495 | 0.459 |
| random forest (100 trees, default) | 1.000 | 0.823 | 0.625 | 0.437 | 0.514 |

Decision-tree `max_depth` sweep:

| max_depth | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| train accuracy | 0.815 | 0.832 | 0.839 | 0.844 | 0.863 | 0.883 | 0.908 | 0.924 | 0.944 | 0.957 |
| val churn F1 | 0.434 | 0.413 | 0.408 | 0.422 | 0.529 | **0.545** | 0.488 | 0.489 | 0.468 | 0.440 |

Training accuracy keeps rising to 0.957 while validation F1 peaks at depth 6 and then falls to 0.440. That widening gap shows the tree memorising noise in the 1,440 training rows instead of learning patterns that carry over to new subscribers. A greedy tree takes whichever split looks best at each step and never revisits it, so with no depth limit it keeps splitting until every leaf is pure and its last splits fit individual subscribers.

### B5. Cross-validated tuning

`GridSearchCV(scoring="f1")` with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, run on the training rows only.

| model | combinations | model fits | best parameters | best mean CV F1 | CV F1 std |
|---|---|---|---|---|---|
| logistic regression | 5 | 25 | C=100 | 0.507 | 0.035 |
| random forest | 45 | 225 | max_depth=8, max_features=5, n_estimators=100 | 0.439 | 0.061 |

Logistic regression CV F1 by C: 0.01 → 0.415, 0.1 → 0.500, 1 → 0.503, 10 → 0.505, 100 → 0.507. Every C ≥ 0.1 is within 0.01 of the best.

Logistic regression is the more consistent model across folds: its standard deviation (0.035) is about half the forest's (0.061). That matters because a model whose score swings with the particular slice of data it sees gives a less trustworthy estimate of how it will do next month. The forest's fold-to-fold spread is bigger than the gap between many of its parameter settings.

### B6. Cost-based threshold, then one test evaluation

Each tuned model's validation probabilities were scored at every threshold from 0.10 to 0.90 in steps of 0.05, with cost = 1,200 × missed churners + 300 × needless offers.

| threshold | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.35 | 0.40 | 0.45 | 0.50 | 0.60 | 0.70 | 0.90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| logistic regression val cost (INR) | 65,400 | 61,200 | **56,400** | 60,600 | 61,500 | 62,400 | 63,900 | 66,600 | 72,300 | 79,500 | 85,800 | 109,200 |
| random forest val cost (INR) | 76,800 | 63,600 | 55,800 | 54,300 | **53,100** | 58,800 | 58,200 | 66,000 | 75,600 | 100,500 | 109,200 | 123,600 |

The cheapest validation thresholds are 0.30 for the random forest (INR 53,100) and 0.20 for logistic regression (INR 56,400). Both are far below the default 0.5, because a missed churner costs four times a needless offer. The full curve, including 0.55, 0.65, 0.75, 0.80 and 0.85, is in `outputs/reports/part_b.md`.

**Test set, used once, at each model's own validation threshold:**

| policy | threshold | TN | FP | FN | TP | precision | recall | F1 | cost (INR) | % of no-action |
|---|---|---|---|---|---|---|---|---|---|---|
| random forest (selected) | 0.30 | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54,900 | 44.4% |
| logistic regression | 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 | 41.3% |
| no action | – | – | – | – | – | – | – | – | 123,600 | 100% |
| offer everybody | – | – | – | – | – | – | – | – | 113,100 | 91.5% |

**Selected model: the tuned random forest at threshold 0.30.**

The forest was chosen on validation cost (INR 53,100 against 56,400 for logistic regression), before the test set was opened. Its accuracy edge comes from capturing interactions such as "many support calls *and* no auto-renew", which a linear model can only approximate. Logistic regression is easier to explain to the retention desk, because each coefficient reads directly as "more support calls → more risk", while the forest needs its importance ranking (B7) as the explanation. We accept that trade because the cost saving is the desk's actual goal, and the importances still give a clear, ranked list of drivers. On the test set logistic regression turned out slightly cheaper (51,000 against 54,900), but switching on that basis would turn the test set into a second validation set, so the choice stands.

Test-set bars for the selected forest: cost INR 54,900, which is 44.4% of the no-action cost and below the bar of INR 74,160 (60%); recall 0.718 (bar 0.55); F1 0.607 (bar 0.50). **All three bars pass.**

### B7. Explain, persist and score

Top 5 random-forest feature importances:

| feature | importance | business reading |
|---|---|---|
| support_calls_90d | 0.196 | Repeated calls to support are the strongest sign of an unhappy subscriber. |
| recency_days | 0.091 | The longer since the last successful recharge, the closer the subscriber is to lapsing. |
| tenure_months | 0.082 | New subscribers have not built a habit yet and leave more easily. |
| n_success_6m | 0.079 | A steady recharge history means an engaged, stable account. |
| hd_hours_per_week | 0.067 | Heavy HD viewers get value from the service and stay. |

Signs of the logistic-regression coefficients (standardised features):

| feature | coefficient | business reading |
|---|---|---|
| support_calls_90d | +1.075 | Each extra support call raises churn risk: fix service issues early. |
| tenure_months | −0.511 | Longer-tenured subscribers are less likely to leave: loyalty offers suit them. |
| n_failed_6m | +0.211 | Failed recharges push subscribers out: an auto-renew setup call helps. |
| recency_days | +0.273 | A long gap since the last successful recharge signals drifting away. |
| monthly_recharge_inr | −0.223 | Higher-plan subscribers are slightly stickier. |

**Persistence.** The selected pipeline (preprocessor plus random forest) is saved with `joblib.dump` to `outputs/churn_model.joblib`. Reloaded with `joblib.load`, it reproduces the original test probabilities and predictions exactly (checked in code). The chosen threshold is stored next to it in `outputs/churn_model_meta.json`. `outputs/test_scores.csv` has 480 rows with columns `subscriber_id`, `churn_probability`, `churned`.

**No test rows leaked into any fitted step.** No imputer, scaler, encoder, model or threshold search saw a test row. The order of use was:
1. **Training rows (1,440):** fit the preprocessor and every model, including the 5-fold cross-validation inside both grid searches.
2. **Validation rows (480):** leakage experiment, baseline and model comparison, depth sweep, cost curve and threshold choice, and selection of the final model.
3. **Test rows (480):** one final evaluation of the two tuned models at their already-chosen thresholds, then scoring for `test_scores.csv`.

## Part C

Code: `part_c.py`. It reads `data/clean/subscribers.csv` and `outputs/test_scores.csv`.

### C1. K-means segments

The inputs are `tenure_months`, `hours_watched_per_week` and `monthly_recharge_inr` for all 2,400 subscribers, standardised with `StandardScaler`. Each K uses `KMeans(n_clusters=K, n_init=10, random_state=42)`.

| K | inertia | inertia drop vs K−1 | silhouette |
|---|---|---|---|
| 2 | 3728.2 | – | 0.420 |
| 3 | 2813.0 | 915.2 | 0.346 |
| 4 | 2193.9 | 619.1 | 0.340 |
| 5 | 1781.1 | 412.8 | 0.343 |
| 6 | 1502.5 | 278.6 | 0.344 |
| 7 | 1292.8 | 209.7 | 0.364 |
| 8 | 1191.4 | 101.4 | 0.336 |

**Chosen K = 4.** The elbow bends around K = 3 to 4: the first two extra clusters each remove 600 or more units of inertia, and after K = 4 every step removes less. Among the allowed values 3, 4 and 5 the silhouette is flat (0.340 to 0.346), so it cannot decide. Business interpretability does. K = 4 separates new joiners from long-tenured budget viewers, while K = 3 merges them. K = 5 splits the new joiners into two groups that would get the same action.

K = 8 always has lower inertia than K = 2 because more centroids can only bring every point closer to its nearest one, so inertia keeps falling all the way to zero at one cluster per subscriber. K = 2 has the best silhouette because the data has one dominant split, high-spend heavy viewers against everyone else, and two broad, well-separated groups score high even though they hide useful differences. Neither fact alone picks K: inertia always favours more clusters and silhouette favours coarse ones, so the choice weighs the elbow and the silhouette against segments the business can act on.

### C2. Segment profiles (K = 4)

| segment_id | segment name | size | mean tenure (months) | mean hours/week | mean monthly recharge (INR) | churn rate | recommended action |
|---|---|---|---|---|---|---|---|
| 3 | **New Joiner At-Risk** (highest churn) | 784 | 6.3 | 14.9 | 514 | 32.8% | Onboarding call in the first 6 months, auto-renew setup and a free add-on trial to build the habit. |
| 0 | Budget Light Viewers | 593 | 23.6 | 7.1 | 301 | 22.4% | Keep the price right: steer to Basic plans, remind before each recharge, avoid costly offers. |
| 1 | Loyal Mainstream Viewers | 543 | 34.2 | 22.2 | 560 | 13.4% | Reward loyalty and upsell: HD upgrade or an extra add-on pack at a loyalty price. |
| 2 | **Premium Binge Watchers** (highest recharge) | 480 | 34.2 | 33.6 | 942 | 10.6% | Protect the high-value base: priority technician visits, early access to new HD and sports packs. |

Cluster numbers are only labels with no order: segment 3 is not "more" than segment 0. The names are given by rule in code. Premium is the segment with the highest mean recharge, At-Risk is the one with the highest churn rate, and of the remaining two the one with fewer viewing hours is Budget. The churn label was used only to describe the segments, never to build them.

**Assigning a new subscriber by hand** (tenure 4 months, 15 hours per week, INR 520 per month). It is scaled with the fitted scaler's mean and scale to (−1.206, −0.323, −0.143). Its Euclidean distances to the four centroids are:

| segment | distance |
|---|---|
| New Joiner At-Risk | **0.153** |
| Budget Light Viewers | 1.708 |
| Loyal Mainstream Viewers | 2.094 |
| Premium Binge Watchers | 3.117 |

The nearest centroid is New Joiner At-Risk, at 0.153, and `kmeans.predict` returns the same segment (checked in code). `outputs/segments.csv` holds `subscriber_id`, `segment_id` and `segment_name` for all 2,400 subscribers.

### C3. Collinearity and a spend model with Ridge and Lasso

Correlation of the viewing columns:

| | hours | HD hours | sports hours | channels |
|---|---|---|---|---|
| hours_watched_per_week | 1.000 | 0.979 | 0.947 | 0.938 |
| hd_hours_per_week | 0.979 | 1.000 | 0.927 | 0.921 |
| sports_hours_per_week | 0.947 | 0.927 | 1.000 | 0.891 |
| channels_watched | 0.938 | 0.921 | 0.891 | 1.000 |

Five pairs have |r| > 0.9: hours–HD 0.979, hours–sports 0.947, hours–channels 0.938, HD–sports 0.927 and HD–channels 0.921. Sports–channels (0.891) is just below the line.

**Spend model.** It predicts `next_cycle_recharge_inr` for the 1,886 subscribers who stayed, from seven features. `train_test_split(test_size=0.2, random_state=42)` gives 1,508 training rows and 378 test rows. Each model is a `StandardScaler` + model pipeline, and alpha is chosen by `GridSearchCV(cv=5, scoring="r2")` on the training rows.

| model | best alpha | CV R² | test R² | test MAE (INR) | test RMSE (INR) |
|---|---|---|---|---|---|
| LinearRegression | – | 0.9941 | 0.993 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.993 | 20.16 | 24.70 |
| Lasso (max_iter=10000) | 0.1 | 0.9941 | 0.993 | 20.11 | 24.65 |

Coefficients on standardised features:

| feature | Linear | Ridge | Lasso |
|---|---|---|---|
| monthly_recharge_inr | 269.902 | 269.898 | 269.600 |
| tenure_months | 0.008 | 0.008 | **0** |
| hours_watched_per_week | −5.194 | −5.182 | **0** |
| hd_hours_per_week | 33.833 | 33.826 | 30.980 |
| sports_hours_per_week | 25.160 | 25.158 | 23.867 |
| channels_watched | 0.981 | 0.981 | **0** |
| support_calls_90d | −1.026 | −1.026 | −0.931 |

**Lasso sets exactly three coefficients to zero:** `tenure_months`, `hours_watched_per_week` and `channels_watched`. Total hours is almost a copy of HD hours plus sports hours (r 0.979 and 0.947), so once those two are in the model it adds almost no new information; `tenure_months` is dropped for a simpler reason, because it does not enter spend at all. Lasso's L1 penalty charges for every unit of coefficient size, so it is cheaper to put all the weight on one of the correlated copies and set the redundant one to exactly zero than to spread small weights across them.

**Stability experiment.** Five 80% subsamples of the training rows are drawn with `X_train.sample(frac=0.8, random_state=k)` for k = 0 to 4. On each, the `hours_watched_per_week` coefficient is refitted on standardised data:

| subsample | LinearRegression | Ridge(alpha=30) |
|---|---|---|
| k=0 | −5.731 | 13.260 |
| k=1 | −1.712 | 15.554 |
| k=2 | −4.839 | 13.581 |
| k=3 | −7.736 | 13.024 |
| k=4 | −4.733 | 13.786 |
| **population std (ddof=0)** | **1.945** | **0.896** |
| sample std (ddof=1) | 2.175 | 1.001 |

The plain regression's coefficient on hours swings by a factor of 4.5 between subsamples, and it is *negative*, as if watching more meant spending less. That only happens because hours is tangled up with HD hours and sports hours, so the model can trade weight between them almost freely. Ridge halves the spread and gives a sensible positive sign. When features are this correlated, the predictions are trustworthy (R² 0.993 either way), but no single coefficient should be read as "the effect of one more hour". Only the combined effect of the correlated group is reliable.

### C4. Revenue at risk

For the 480 test subscribers of Part B, the best Ridge pipeline predicts the next-cycle recharge for everyone, including those who left. Then revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr. The top 15 are in `outputs/retention_priority.csv`:

| subscriber_id | churn probability | predicted next recharge (INR) | revenue at risk (INR) | segment | churned |
|---|---|---|---|---|---|
| TP00798 | 0.8176 | 973.55 | 796.00 | Premium Binge Watchers | 1 |
| TP02346 | 0.7270 | 1,012.06 | 735.79 | Premium Binge Watchers | 1 |
| TP02228 | 0.5828 | 1,194.10 | 695.89 | Premium Binge Watchers | 1 |
| TP00923 | 0.5319 | 1,298.76 | 690.81 | Premium Binge Watchers | 1 |
| TP00986 | 0.7046 | 908.66 | 640.20 | New Joiner At-Risk | 1 |
| TP00453 | 0.5758 | 1,037.07 | 597.15 | New Joiner At-Risk | 1 |
| TP00061 | 0.6887 | 866.39 | 596.67 | New Joiner At-Risk | 1 |
| TP01620 | 0.6533 | 893.39 | 583.63 | New Joiner At-Risk | 1 |
| TP00188 | 0.6572 | 784.09 | 515.33 | Loyal Mainstream Viewers | 1 |
| TP02317 | 0.4429 | 1,116.04 | 494.27 | Premium Binge Watchers | 1 |
| TP01548 | 0.3662 | 1,320.75 | 483.71 | Premium Binge Watchers | 0 |
| TP01015 | 0.4021 | 1,195.13 | 480.60 | Premium Binge Watchers | 0 |
| TP00834 | 0.6513 | 726.82 | 473.37 | New Joiner At-Risk | 1 |
| TP00447 | 0.4435 | 1,059.25 | 469.76 | New Joiner At-Risk | 0 |
| TP02113 | 0.7454 | 621.59 | 463.35 | Loyal Mainstream Viewers | 1 |

These 15 subscribers hold **INR 8,716.53** of next-cycle revenue at risk, and **12 of the 15 actually churned** (80%, against a 21.5% base rate; the bar is at least 9). Across all 480 test subscribers the revenue at risk is INR 63,005.13.

This list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.

## Part D

Code:
- `llm_client.py`: the API client
- `part_d1_client.py`: the client demonstrations
- `part_d2_classify.py`: the ticket classifier
- `part_d3_extract.py`: ticket extraction
- `rag.py` and `part_d4_rag.py`: retrieval and its evaluation
- `copilot.py`: retention briefs

Every model call goes through `call_llm` to the offline `mock_llm.py`, and `mock_llm.reset()` is called before every independent run. **Embeddings:** Chroma's built-in `embedding_functions.ONNXMiniLM_L6_V2()`. It runs the same all-MiniLM-L6-v2 model without PyTorch, as the brief allows, and was used instead of `SentenceTransformerEmbeddingFunction`.

### D1. A reliable client (`llm_client.py`)

`call_llm(messages, temperature=0.0, max_tokens=300)` works as follows:
- It builds the `Authorization: Bearer …` and `Content-Type: application/json` headers and the payload (`model` "openai/gpt-4o-mini", `messages`, `temperature`, `max_tokens`).
- It posts to `mock_llm.post(mock_llm.URL, …)` and returns the text only on status 200.
- It retries **only HTTP 429**, at most 3 times, waiting `BASE_DELAY × 2**n` seconds before retry n (n = 0, 1, 2; `BASE_DELAY = 0.05`).
- It raises a clear `LLMError` straight away, without retrying, for 400, 401 and 404.
- It notes `finish_reason == "length"`: it logs a warning ("reply truncated"), counts it, and `call_llm_full` returns the finish reason and a `truncated` flag alongside the text.

**Live mode by configuration alone.** With `LLM_MODE=live` set, the same function sends the same request with `requests.post` to `LLM_URL` (default: the OpenRouter chat-completions URL). The key comes from the `LLM_API_KEY` environment variable or from a `.env` file, which is listed in `.gitignore`. The code never contains a key. No live call is made anywhere in this project.

Demonstrations, with `mock_llm.reset()` before each:

| demonstration | result |
|---|---|
| (a) request with no Authorization header | **401**, raised as `LLMError` without retrying |
| (a) request to a wrong URL | **404**, raised as `LLMError` without retrying |
| (b) `max_tokens=3` | `finish_reason` = **"length"**; the text is cut to "I am" |
| (c) "What is my name?" sent alone | "I do not know your name." |
| (c) the same question after "My name is Asha." and an assistant reply in the same `messages` list | "Your name is Asha." The model has no memory: context exists only if the client re-sends it. |
| (d) 30 simple calls in a loop | 30 succeeded, **3** rate-limited responses, all 3 recovered by retry, **33** calls to `post` in total |

### D2. Prompt design and few-shot classification

The chain is `ChatPromptTemplate.from_messages([("system", …), ("human", "{ticket}")]) | lc_llm | StrOutputParser()`. `lc_llm` is a plain Python function: it reads `.to_messages()`, maps `.type` (system / human / ai) to API roles and calls `call_llm`. It runs on the 146 readable tickets; the four `...` tickets are dropped.

- **Weak:** `TICKET CLASSIFIER. Classify the ticket.`
- **Strong zero-shot:** the marker, a role (support triage assistant), the task, exactly the four allowed labels, "Respond with only the label", and "Do not create new labels".
- **Few-shot:** the strong prompt plus the 13 examples from `few_shot_examples.csv`, each written as `Ticket: <text>` on one line and `Label: <label>` on the next.

| prompt | valid labels | correct | accuracy | rate limits recovered |
|---|---|---|---|---|
| weak | 0 of 146 | 0 | 0.00% | 18 |
| strong zero-shot | 146 of 146 | 123 | 84.25% | 18 |
| few-shot | 146 of 146 | **142** | **97.26%** | 18 |

The weak prompt never returns a usable label. It answers in prose, for example "This looks like a cancellation ticket because the customer mentions cancel.", so 0 of 146 outputs are valid. Per-ticket outputs are in `outputs/ticket_classification.csv`.

The four tickets the few-shot prompt still gets wrong:

| ticket | text | true | few-shot |
|---|---|---|---|
| T0041 | Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan. | plan_change | billing |
| T0094 | I want to cancel my subscription because the picture keeps freezing. | cancellation | signal |
| T0110 | Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night. | signal | cancellation |
| T0136 | Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help. | signal | cancellation |

**What they have in common:** each one mentions **two intents**. The real request comes with a second topic mentioned in passing, and sometimes the second topic is negated ("I do not want to cancel", "recharge went through fine"). The classifier counts topic words and cannot tell the main request from the side remark.

**How to fix them:** add a few labelled examples of exactly this mixed-intent pattern, and tell the model in the prompt that the label is the customer's *main request*, ignoring topics that are negated or given only as background. A sturdier fix is a two-step prompt that first extracts the request sentence and then classifies only that sentence.

**Chain-of-thought** is worth its extra tokens when the label depends on reasoning across clauses: negations, a cause versus a request, or several conditions to weigh, where a wrong label is expensive. It is not needed here. Few-shot already reaches 97% at one label-sized output per ticket, and asking for reasoning would multiply the output tokens on every one of the 146 calls to fix at most four tickets.

### D3. Validated structured extraction

The Pydantic model is `TicketRecord`: `subscriber_id: Optional[str]`, `category: Literal["billing","signal","plan_change","cancellation","other"]`, `urgency: int = Field(ge=1, le=5)` and `wants_refund: bool`. Three hand-made inputs show what Pydantic does:

| input | result | field / error type |
|---|---|---|
| `urgency="3"` (string) | accepted and converted to the integer 3 | – |
| `urgency=9` | `ValidationError` | `urgency` → `less_than_equal` |
| `category="refund"` | `ValidationError` | `category` → `literal_error` |

**The chain** is `prompt | lc_llm | PydanticOutputParser(pydantic_object=TicketRecord)`. The system message starts with `TICKET EXTRACTOR` and embeds `parser.get_format_instructions()` through the prompt's `partial` method. The human message is exactly the ticket text.

When parsing raises `OutputParserException`, the bad reply is appended as an assistant message, followed by a user message `VALIDATION ERROR: <error text>`, and the model is asked again, up to 2 retries. A ticket that still fails is recorded as `manual_review` and the run carries on. All 150 tickets are processed in file order after `mock_llm.reset()`.

| outcome | tickets |
|---|---|
| valid on the first attempt | **118** |
| valid after one retry | **28** |
| manual_review (the four `...` tickets: T0018, T0059, T0104, T0141) | **4** |

**First-attempt failures: 32.**
- **16 replies are not valid JSON:**
  - 12 are wrapped in chatty prose ("Sure! Here is the extracted record: {'…'}", with single quotes)
  - 4 come from unreadable tickets ("I am unable to extract anything from this ticket.")
- **16 replies are valid JSON that breaks the schema:**
  - 10 have a category outside the list ("Billing Issue")
  - 6 have urgency 7

The run recovered 23 rate-limited responses. Of the 146 valid records, 31 have `wants_refund` true and 75 have a null `subscriber_id`. `outputs/ticket_extractions.jsonl` has one line per ticket with `ticket_id`, `status`, `attempts` and `record` (`model_dump_json()`, or null).

**In production,** `manual_review` tickets go to a human queue together with their original text and the last error. Nothing is auto-actioned on them: no refund, no closure. The `manual_review` rate is monitored, because a sudden rise means the prompt, the model or the incoming ticket format has changed.

### D4. Retrieval-augmented policy assistant (`rag.py`)

**(a) Chunking.** `chunk_text(text, size=400, overlap=60)` starts chunks at 0, 340, 680, … and keeps a start only while `start + overlap < len(text)`. That gives **13 chunks**: cancellation 2, plan change 3, recharge and refund 3, retention offers 3, technical support 2.

**(b) Store.** `chromadb.Client()` (in memory), a collection with `configuration={"hnsw": {"space": "cosine"}}`, ONNXMiniLM_L6_V2 embeddings, ids `<file>#<n>` and metadata `{source, chunk}`. Similarity is reported as 1 − cosine distance. `retrieve(query, k=3)` returns source, chunk, similarity and text.

**(c) Retrieval evaluation** on the 16 questions of `policy_eval.csv`:

| question | expected file | top-1 file | top-1 similarity | hit@3 | keyword baseline |
|---|---|---|---|---|---|
| My top-up money was deducted … When will I get it back? | recharge_and_refund | recharge_and_refund | 0.637 | ✓ | ✗ cancellation |
| I paid cash at a shop and need my money returned … | recharge_and_refund | recharge_and_refund | 0.575 | ✓ | ✓ |
| I topped up the wrong customer ID by mistake … | recharge_and_refund | recharge_and_refund | 0.439 | ✓ | ✓ |
| What happens if my automatic payment does not go through? | recharge_and_refund | recharge_and_refund | 0.453 | ✓ | ✗ cancellation |
| Can I switch to a cheaper pack right away? | plan_change | plan_change | 0.492 | ✓ | ✗ retention_offers |
| How many extra channel packs can I keep at once? | plan_change | plan_change | 0.407 | ✓ | ✓ |
| What does it cost to get an HD capable box … Standard plan? | plan_change | plan_change | 0.617 | ✓ | ✓ |
| Which discount does a long-term subscriber who is likely to leave get? | retention_offers | retention_offers | 0.612 | ✓ | ✓ |
| Can a customer take two offers back to back? | retention_offers | retention_offers | 0.482 | ✓ | ✓ |
| My picture keeps breaking up and freezing … | technical_support | technical_support | 0.334 | ✓ | ✓ |
| How soon does an engineer visit a Premium customer's home? | technical_support | technical_support | 0.540 | ✓ | ✓ |
| What is the fee for not sending the set top box back … | cancellation | cancellation | 0.576 | ✓ | ✓ |
| Who won the cricket world cup final? | – | (recharge_and_refund) | 0.069 | – | – |
| Give me a recipe for paneer butter masala. | – | (plan_change) | −0.047 | – | – |
| Does the company offer a student discount? | – | (retention_offers) | 0.295 | – | – |
| Is international roaming available on the mobile app? | – | (plan_change) | 0.304 | – | – |

| figure | value |
|---|---|
| answerable questions with the correct file in the top 3 | **12 of 12** |
| answerable questions with the correct top-1 file | **12 of 12** |
| answerable top-1 similarity | 0.334 to 0.637 (mean 0.514) |
| unanswerable top-1 similarity | 0.069, −0.047, 0.295, 0.304 |
| keyword baseline, top-1 correct | **9 of 12** |

Subscribers ask in their own words ("top-up", "automatic payment", "cheaper pack") while the policies use the company's terms ("recharge", "auto-renew", "downgrade"). Word overlap therefore finds nothing or the wrong file, but embeddings place these synonyms close together in meaning. The keyword baseline also lets common words such as "subscriber" or "account" pull a question towards the wrong file.

Of the four unanswerable questions, **"Is international roaming available on the mobile app?" (0.304)** comes closest to being mistaken for an answerable one, and "Does the company offer a student discount?" (0.295) is next. Both sound like real customer-service questions and share policy vocabulary: "app" appears in the closure and app-issue rules, and "discount" in the retention offers. The cricket and recipe questions are clearly off-topic.

**(d) Calibrate and ground.** The rejection threshold is the midpoint of the lowest answerable similarity (0.334) and the highest unanswerable one (0.304): (0.334 + 0.304) / 2 ≈ **0.32**. **The margin is thin.** The window between the two ranges is only 0.03 wide, so the threshold sits 0.014 below the weakest real question ("picture keeps breaking up", 0.334) and 0.016 above the roaming question. A different embedding build or slightly different wording could flip either one. Nothing flipped in this run.

`answer(question)` returns exactly `I don't have enough information to answer that.` without calling the model when the best similarity is below 0.32. Otherwise it sends two messages:
- a system message starting with `POLICY ASSISTANT` that says to answer using only the context below, and to say it does not have enough information otherwise
- the user message `CONTEXT:` followed by three `[<file name>]`-labelled chunks separated by blank lines, then `QUESTION:` and the question

| run | result |
|---|---|
| grounded answers that contain the expected fact | **12 of 12** |
| unanswerable questions given the exact fallback sentence | **4 of 4** |
| ungrounded prompt (`POLICY ASSISTANT. Answer the question.`, no threshold) | all 16 questions get the **same** confident invented answer: "As of my last update, this is usually processed within 3 working days and the fee is typically INR 500." |

The cash-refund answer comes back as a stitched fragment ("…within 10 working scriber's bank account…") because a chunk boundary cuts that sentence. The fact "10 working days" is still present, which is what the evaluation checks. All 16 questions with their answers are in `outputs/rag_eval.csv`.

**(e) Chunk size matters.**

| chunking | chunks | expected fact in the top-3 chunks (12 answerable) | grounded answers containing the fact |
|---|---|---|---|
| 400 / 60 | 13 | 12 of 12 | 12 of 12 |
| 200 / 30 | 25 | 11 of 12 | 8 of 12 |

A 200-character chunk is about two sentences, so many policy sentences are cut in half. The words that match the question then land in one chunk and the number that answers it in the next. Retrieval finds the chunk that sounds right but lacks the fact, and the answer, built from the best-matching sentence, comes out as a fragment without the number.

### D5. The Retention Copilot (`copilot.py`)

`build_brief(subscriber_id)` does six things for each of the 15 subscribers in `outputs/retention_priority.csv`:

1. **Reads facts with SQL.** It reads `tenure_months` and `n_failed_6m` from `data/tataplay.db`. The failed count is a `LEFT JOIN` with `COALESCE(SUM(…), 0)` over recharges up to 2026-03-31. It also reads the subscriber's row and recharges and builds the full feature row with `features.build_model_table`, the same function Part B used. SQLite `None` values are turned into `NaN` first, and the SQL count is asserted to equal the feature function's.
2. **Checks the risk score.** It takes `churn_probability` from the file and re-scores the subscriber with `outputs/churn_model.joblib`. **The two agree to 4 decimals for all 15** (asserted in code). The risk band is High if p ≥ 0.40, Medium if p ≥ 0.20, otherwise Low.
3. **Reads the segment** from `outputs/segments.csv`.
4. **Retrieves the top 3 policy chunks** for "retention offer for a {band} risk subscriber with {tenure} months tenure and {n_failed} failed recharges".
5. **Calls the model.** The system message starts with `RETENTION BRIEF`, asks for one JSON object only, and says to use only the policy context. The user message has a `FACTS:` block (subscriber_id, risk_band, integer tenure_months, integer failed_recharges_6m, segment), a blank line, then `POLICY CONTEXT:` with the three labelled chunks.
6. **Validates the reply.** It checks the reply against the Pydantic model `RetentionBrief` with the same parse-and-retry loop as D3. On top of that it checks that the returned `subscriber_id` and `risk_band` equal the ones sent, and that `policy_source` is a real policy file name.

The briefs are written to `outputs/retention_briefs.jsonl`.

| subscriber | p(churn) | band | tenure | failed 6m | segment | recommended action (brief) | follows the rule |
|---|---|---|---|---|---|---|---|
| TP00798 | 0.8176 | High | 13 | 3 | Premium Binge Watchers | auto-renew setup call + 7 day grace | ✓ |
| TP02346 | 0.7270 | High | 52 | 4 | Premium Binge Watchers | auto-renew setup call + 7 day grace | ✓ |
| TP02228 | 0.5828 | High | 22 | 1 | Premium Binge Watchers | 15 percent loyalty discount | ✓ |
| TP00923 | 0.5319 | High | 46 | 1 | Premium Binge Watchers | 15 percent loyalty discount | ✓ |
| TP00986 | 0.7046 | High | 0 | 0 | New Joiner At-Risk | free add-on pack for 2 months | ✓ |
| TP00453 | 0.5758 | High | 6 | 1 | New Joiner At-Risk | free add-on pack for 2 months | ✓ |
| TP00061 | 0.6887 | High | 0 | 0 | New Joiner At-Risk | free add-on pack for 2 months | ✓ |
| TP01620 | 0.6533 | High | 5 | 1 | New Joiner At-Risk | free add-on pack for 2 months | ✓ |
| TP00188 | 0.6572 | High | 38 | 3 | Loyal Mainstream Viewers | auto-renew setup call + 7 day grace | ✓ |
| TP02317 | 0.4429 | High | 34 | 2 | Premium Binge Watchers | 15 percent loyalty discount | ✓ |
| TP01548 | 0.3662 | Medium | 34 | 2 | Premium Binge Watchers | no retention offer applies | ✓ |
| TP01015 | 0.4021 | High | 16 | 2 | Premium Binge Watchers | 15 percent loyalty discount | ✓ |
| TP00834 | 0.6513 | High | 10 | 2 | New Joiner At-Risk | free add-on pack for 2 months | ✓ |
| TP00447 | 0.4435 | High | 1 | 0 | New Joiner At-Risk | free add-on pack for 2 months | ✓ |
| TP02113 | 0.7454 | High | 50 | 3 | Loyal Mainstream Viewers | auto-renew setup call + 7 day grace | ✓ |

**All 15 briefs pass Pydantic validation and the consistency checks, and every one follows the rule and cites `retention_offers_policy.txt`.**
- Per risk band: **High 14, Medium 1**.
- Per action: **free add-on pack 6**, **auto-renew setup call 4**, **15 percent discount 4**, **"No retention offer applies" 1**.

TP01015 sits on the High cut-off at p = 0.4021. In this build it is High, which gives the 14 / 1 split the brief anticipates instead of the reference's 13 / 2. The extra High subscriber has 16 months' tenure and 2 failed recharges, so it takes the 15 percent discount. The add-on pack count of 6 against the reference's 5 is a separate small shift: probabilities near the cut-off differ slightly between library builds. In every case the counts follow from these probabilities and the rule.

The rule, as written in `retention_offers_policy.txt` and checked in code for every brief:

| condition (checked top to bottom) | offer |
|---|---|
| High risk **and** 3 or more failed recharges in the last six months | auto-renew setup call and a 7 day grace extension (instead of a discount) |
| otherwise High risk **and** tenure ≥ 12 months | loyalty discount of 15 percent on the next three recharges |
| otherwise High risk | free add-on pack for 2 months |
| Medium or Low risk | no retention offer (offers are made only to High-risk subscribers or those who requested closure) |

## Limitations and Next Steps

1. **Synthetic data.** Every pattern, including the churn drivers, was generated by a known formula, so real subscribers will be noisier. Next step: retrain and re-check every number on a real export before any decision rests on it.
2. **A single time window.** The model learns from one window (Oct 2025 to Mar 2026) and one label month (April 2026), and it is validated with a random split, not on a later month. Next step: backtest on several months with a time-based split, then watch drift and recalibrate.
3. **A deterministic mock instead of a real model.** The classifier, extractor, policy assistant and brief writer are scored against `mock_llm.py`, whose behaviour is rule-based and keyword-driven. A real LLM would make different and less predictable mistakes. Next step: run the same evaluation sets with `LLM_MODE=live`, and keep the Pydantic validation, consistency checks and `manual_review` route as guards.
4. **The priority list is built from the test set.** `retention_priority.csv` ranks subscribers whose outcome is already known, so it shows the method and is not a forward-looking result. Next step: score the whole current base each month and measure how many flagged subscribers actually leave.
5. **A thin retrieval-threshold margin.** The 0.32 cut-off sits only about 0.015 from both the weakest answerable question and the closest unanswerable one, and it was tuned on just 16 questions. Next step: collect a larger set of real support questions, re-calibrate, and log refusals for review.
6. **Small, hand-written evaluation sets and costs.** The 146 tickets, 16 policy questions and the INR 1,200 / 300 cost assumptions drive the threshold and model choice. Next step: confirm the costs with finance, and grow the labelled sets with real tickets that mention two intents.
7. **No offer history or uplift model.** The copilot cannot check the policy's "one offer at a time" and "no new offer within 180 days" rules, because offer history is not in the data. It also predicts who will leave, not who an offer would actually keep. Next step: log offers and outcomes, then model uplift.
