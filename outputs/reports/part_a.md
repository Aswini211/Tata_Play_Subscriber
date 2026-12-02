### A2. Audit of the raw tables

**subscribers.csv** shape: 2,415 rows x 17 columns

| column | dtype | missing | missing_pct |
|---|---|---|---|
| subscriber_id | str | 0 | 0.0 |
| city | str | 0 | 0.0 |
| plan_id | str | 0 | 0.0 |
| tenure_months | int64 | 0 | 0.0 |
| age | float64 | 99 | 4.1 |
| payment_mode | str | 116 | 4.8 |
| auto_renew | str | 0 | 0.0 |
| add_on_count | int64 | 0 | 0.0 |
| monthly_recharge_inr | int64 | 0 | 0.0 |
| hours_watched_per_week | float64 | 0 | 0.0 |
| hd_hours_per_week | float64 | 0 | 0.0 |
| sports_hours_per_week | float64 | 0 | 0.0 |
| channels_watched | int64 | 0 | 0.0 |
| support_calls_90d | int64 | 0 | 0.0 |
| closure_request_logged | str | 0 | 0.0 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0.0 |

**recharges.csv** shape: 13,055 rows x 6 columns

| column | dtype | missing | missing_pct |
|---|---|---|---|
| recharge_id | str | 0 | 0.0 |
| subscriber_id | str | 0 | 0.0 |
| recharge_date | str | 0 | 0.0 |
| amount_inr | str | 0 | 0.0 |
| status | str | 0 | 0.0 |
| channel | str | 0 | 0.0 |

| table | figure | value |
|---|---|---|
| subscribers | rows | 2415 |
| subscribers | exact duplicate rows | 15 |
| subscribers | distinct subscriber_id | 2400 |
| subscribers | blank age | 99 |
| subscribers | age values outside 10-100 | 6 |
| subscribers | blank payment_mode | 116 |
| subscribers | distinct raw city spellings | 22 |
| subscribers | distinct raw auto_renew spellings | 6 |
| subscribers | blank next_cycle_recharge_inr | 516 |
| recharges | rows | 13055 |
| recharges | exact duplicate rows | 60 |
| recharges | distinct recharge_id | 12995 |
| recharges | amount_inr values that are not plain numbers | 366 |
| recharges | distinct raw status spellings | 6 |
| recharges | rows whose subscriber_id is not in subscribers.csv | 10 |

Raw city spellings: ['BENGALURU ', 'Bangalore', 'Bengaluru', 'Bombay', 'Calcutta', 'Chennai', 'Delhi', 'Hyd', 'Hyderabad', 'Kolkata', 'Madras', 'Mumbai', 'New Delhi', 'PUNE', 'Pune', 'bengaluru', 'chennai', 'delhi', 'hyderabad', 'kolkata', 'mumbai', 'pune']

Raw auto_renew spellings: ['N', 'No', 'Y', 'Yes', 'no', 'yes']; raw status spellings: ['FAILED', 'SUCCESS', 'Success', 'failed', 'pending', 'success']

### A3. Cleaning subscribers

| rule | values / rows changed | result |
|---|---|---|
| drop exact duplicate rows | 15 | 2,400 rows remain |
| city: trim, ignore case, map aliases (Bangalore->Bengaluru, Bombay->Mumbai, Madras->Chennai, Calcutta->Kolkata, New Delhi->Delhi, Hyd->Hyderabad) | 892 | 7 cities remain |
| auto_renew: Y / yes -> Yes, N / no -> No | 695 | values Yes / No |
| age outside 10-100 -> missing (not imputed) | 6 | 104 missing ages |

City counts: Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156

auto_renew: No 1,355 / Yes 1,045; missing age 104; missing payment_mode 114; churned 514 of 2,400 (21.42%)

### A4. Cleaning recharges

| rule | values / rows changed | result |
|---|---|---|
| drop exact duplicate rows | 60 | 12,995 rows remain |
| drop rows whose subscriber_id is not a known subscriber | 10 | 12,985 rows remain |
| status: lower-case (SUCCESS / Success -> success, FAILED -> failed) | 5099 | success / failed / pending |
| amount_inr: text such as 'INR 498' rebuilt as the subscriber's monthly_recharge_inr | 364 | all amounts numeric |
| recharge_date: parsed as a date (ISO YYYY-MM-DD) | 0 | 2025-10-01 to 2026-03-28 |

status: success 11,442, failed 1,422, pending 121; total successful recharge amount INR 6,457,573

### A5. SQLite queries

SQLite version 3.45.1; tables: subscribers (2,400 rows), recharges (12,985 rows), plans (6 rows)

**Q1 - revenue by plan** (successful recharges only)

| plan_name | revenue_inr | avg_recharge_inr | subscribers |
|---|---|---|---|
| Premium | 1471199 | 860.35 | 339 |
| Standard | 1323622 | 492.6 | 559 |
| Standard HD | 1283471 | 645.61 | 407 |
| Premium Plus | 1262398 | 1075.3 | 228 |
| Basic | 782554 | 326.61 | 493 |
| Basic Lite | 334329 | 224.83 | 298 |

pandas groupby check for Premium: revenue 1,471,199, avg 860.35, subscribers 339 -> matches SQL: True

**Q2 - never successfully recharged:** 76 subscribers, of whom 68 have tenure_months = 0.

**Q3 - subscribers holding rank 1 per city**

| city | rank_1 | dense_rank_1 | row_number_1 |
|---|---|---|---|
| Bengaluru | 10 | 10 | 1 |
| Chennai | 10 | 10 | 1 |
| Delhi | 5 | 5 | 1 |
| Hyderabad | 5 | 5 | 1 |
| Kolkata | 2 | 2 | 1 |
| Mumbai | 6 | 6 | 1 |
| Pune | 4 | 4 | 1 |

Kolkata, first four rows:

| city | subscriber_id | total | rnk | dense_rnk | row_num |
|---|---|---|---|---|---|
| Kolkata | TP00074 | 6876 | 1 | 1 | 1 |
| Kolkata | TP00917 | 6876 | 1 | 1 | 2 |
| Kolkata | TP00143 | 6582 | 3 | 2 | 3 |
| Kolkata | TP01355 | 6582 | 3 | 2 | 4 |

**Q4 - running total for TP00010:** 5 rows, ending at 2,490

| recharge_id | recharge_date | amount_inr | running_total |
|---|---|---|---|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1494 |
| R000057 | 2026-02-15 | 498 | 1992 |
| R000058 | 2026-03-13 | 498 | 2490 |

