### B1. Class balance

514 of 2,400 subscribers churned (21.42%); 1,886 stayed (78.58%).

### B2. Modelling table and split

recency_days missing for 76 subscribers; 12 numeric + 4 categorical features.

| set | rows | churners |
|---|---|---|
| train | 1440 | 308 |
| validation | 480 | 103 |
| test | 480 | 103 |

Leakage experiment (validation set):

| random forest | val accuracy | val churn F1 |
|---|---|---|
| with leakage columns | 0.983 | 0.961 |
| without leakage columns | 0.823 | 0.514 |

### B3. Preprocessing fitted on training rows only

output columns: 31; learned median age: 38.0; scaler mean tenure_months (train): 22.65 vs full-data mean 22.46; no missing value after transform on train/val/test: True

### B4. Baseline, simple models and overfitting (validation set)

| model | train accuracy | val accuracy | val precision | val recall | val F1 |
|---|---|---|---|---|---|
| majority baseline (always stays) | 0.786 | 0.785 | 0.0 | 0.0 | 0.0 |
| logistic regression | 0.833 | 0.833 | 0.646 | 0.495 | 0.56 |
| decision tree (unrestricted) | 1.0 | 0.75 | 0.429 | 0.495 | 0.459 |
| random forest (default, 100 trees) | 1.0 | 0.823 | 0.625 | 0.437 | 0.514 |

Decision-tree depth sweep:

| max_depth | train accuracy | val churn F1 |
|---|---|---|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.44 |

best validation F1 at depth 6 (0.545)

### B5. Cross-validated tuning (training rows only)

| model | combinations | model fits | best params | best mean CV F1 | CV F1 std |
|---|---|---|---|---|---|
| logistic regression | 5 | 25 | C=100 | 0.507 | 0.035 |
| random forest | 45 | 225 | max_depth=8, max_features=5, n_estimators=100 | 0.439 | 0.061 |

Logistic regression CV F1 for every C:

| C | mean CV F1 | std |
|---|---|---|
| 0.01 | 0.415 | 0.032 |
| 0.1 | 0.5 | 0.041 |
| 1.0 | 0.503 | 0.029 |
| 10.0 | 0.505 | 0.032 |
| 100.0 | 0.507 | 0.035 |

### B6. Cost-based threshold (validation) and one test evaluation

Validation cost curve:

| threshold | logistic regression val cost (INR) | random forest val cost (INR) |
|---|---|---|
| 0.10 | 65400 | 76800 |
| 0.15 | 61200 | 63600 |
| 0.20 | 56400 | 55800 |
| 0.25 | 60600 | 54300 |
| 0.30 | 61500 | 53100 |
| 0.35 | 62400 | 58800 |
| 0.40 | 63900 | 58200 |
| 0.45 | 66600 | 66000 |
| 0.50 | 72300 | 75600 |
| 0.55 | 75300 | 89700 |
| 0.60 | 79500 | 100500 |
| 0.65 | 80400 | 107100 |
| 0.70 | 85800 | 109200 |
| 0.75 | 88500 | 118800 |
| 0.80 | 91800 | 122400 |
| 0.85 | 98400 | 122400 |
| 0.90 | 109200 | 123600 |

- logistic regression: cheapest validation threshold 0.20, validation cost INR 56,400
- random forest: cheapest validation threshold 0.30, validation cost INR 53,100

Selected by validation cost: **random forest** (threshold 0.30).

Test set (used once):

| model | threshold | TN | FP | FN | TP | precision | recall | F1 | cost (INR) | % of no-action |
|---|---|---|---|---|---|---|---|---|---|---|
| logistic regression | 0.2 | 275.0 | 102.0 | 17.0 | 86.0 | 0.457 | 0.835 | 0.591 | 51,000 | 41.3% |
| random forest | 0.3 | 310.0 | 67.0 | 29.0 | 74.0 | 0.525 | 0.718 | 0.607 | 54,900 | 44.4% |
| no action |  |  |  |  |  |  |  |  | 123,600 | 100.0% |
| offer everybody |  |  |  |  |  |  |  |  | 113,100 | 91.5% |

Selected model on test: cost INR 54,900 (44.4% of no-action), recall 0.718, F1 0.607 -> cost <= 60% of no-action (INR 74,160): PASS; recall >= 0.55: PASS; F1 >= 0.50: PASS

### B7. Explain, persist and score

Top 5 random-forest feature importances:

| feature | importance |
|---|---|
| num__support_calls_90d | 0.196 |
| num__recency_days | 0.091 |
| num__tenure_months | 0.082 |
| num__n_success_6m | 0.079 |
| num__hd_hours_per_week | 0.067 |

Logistic-regression coefficients (standardised numeric features):

| feature | coefficient |
|---|---|
| num__tenure_months | -0.511 |
| num__age | 0.027 |
| num__add_on_count | -0.017 |
| num__monthly_recharge_inr | -0.223 |
| num__hours_watched_per_week | -0.043 |
| num__hd_hours_per_week | -0.083 |
| num__sports_hours_per_week | -0.058 |
| num__channels_watched | -0.044 |
| num__support_calls_90d | 1.075 |
| num__n_success_6m | -0.218 |
| num__n_failed_6m | 0.211 |
| num__recency_days | 0.273 |

Saved outputs\churn_model.joblib; reloaded pipeline reproduces the test probabilities and predictions exactly: True

Wrote outputs/test_scores.csv (480 rows; columns subscriber_id, churn_probability, churned).
