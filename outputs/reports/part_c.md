### C1. K-means on tenure, weekly hours and monthly recharge

| K | inertia | silhouette | inertia drop vs K-1 |
|---|---|---|---|
| 2 | 3728.2 | 0.42 |  |
| 3 | 2813.0 | 0.346 | 915.2 |
| 4 | 2193.9 | 0.34 | 619.1 |
| 5 | 1781.1 | 0.343 | 412.8 |
| 6 | 1502.5 | 0.344 | 278.6 |
| 7 | 1292.8 | 0.364 | 209.7 |
| 8 | 1191.4 | 0.336 | 101.4 |

### C2. Profile of the chosen K = 4

| segment_id | segment_name | size | mean_tenure_months | mean_hours_per_week | mean_monthly_recharge_inr | churn_rate | action |
|---|---|---|---|---|---|---|---|
| 0 | Budget Light Viewers | 593 | 23.6 | 7.1 | 301 | 22.4% | Keep the price right: steer to Basic plans and remind before each recharge, avoid costly offers. |
| 1 | Loyal Mainstream Viewers | 543 | 34.2 | 22.2 | 560 | 13.4% | Reward loyalty and upsell: HD upgrade or an extra add-on pack at a loyalty price. |
| 2 | Premium Binge Watchers | 480 | 34.2 | 33.6 | 942 | 10.6% | Protect the high-value base: priority technician visits, early access to new HD/sports packs. |
| 3 | New Joiner At-Risk | 784 | 6.3 | 14.9 | 514 | 32.8% | Onboarding call in the first 6 months, auto-renew setup and a free add-on trial to build the habit. |

New subscriber {'tenure_months': 4, 'hours_watched_per_week': 15, 'monthly_recharge_inr': 520} scaled by hand to [-1.206, -0.323, -0.143]

| segment_id | segment_name | euclidean distance |
|---|---|---|
| 3 | New Joiner At-Risk | 0.153 |
| 0 | Budget Light Viewers | 1.708 |
| 1 | Loyal Mainstream Viewers | 2.094 |
| 2 | Premium Binge Watchers | 3.117 |

Nearest centroid by hand: segment 3 (New Joiner At-Risk) at 0.153; kmeans.predict gives segment 3; agree: True

Wrote outputs/segments.csv (2,400 rows).

### C3. Collinearity and the next-cycle spend model

Correlation matrix of the viewing columns:

| index | hours_watched_per_week | hd_hours_per_week | sports_hours_per_week | channels_watched |
|---|---|---|---|---|
| hours_watched_per_week | 1.0 | 0.979 | 0.947 | 0.938 |
| hd_hours_per_week | 0.979 | 1.0 | 0.927 | 0.921 |
| sports_hours_per_week | 0.947 | 0.927 | 1.0 | 0.891 |
| channels_watched | 0.938 | 0.921 | 0.891 | 1.0 |

| feature 1 | feature 2 | correlation | |r| > 0.9 |
|---|---|---|---|
| hours_watched_per_week | hd_hours_per_week | 0.979 | True |
| hours_watched_per_week | sports_hours_per_week | 0.947 | True |
| hours_watched_per_week | channels_watched | 0.938 | True |
| hd_hours_per_week | sports_hours_per_week | 0.927 | True |
| hd_hours_per_week | channels_watched | 0.921 | True |
| sports_hours_per_week | channels_watched | 0.891 | False |

Spend model data: 1,886 subscribers who stayed -> 1,508 train / 378 test rows

| model | best alpha | CV R2 | test R2 | test MAE | test RMSE |
|---|---|---|---|---|---|
| LinearRegression | - | 0.9941 | 0.993 | 20.16 | 24.7 |
| Ridge | 0.01 | 0.9941 | 0.993 | 20.16 | 24.7 |
| Lasso | 0.1 | 0.9941 | 0.993 | 20.11 | 24.65 |

Coefficients on standardised features:

| index | LinearRegression | Ridge | Lasso |
|---|---|---|---|
| monthly_recharge_inr | 269.902 | 269.898 | 269.6 |
| tenure_months | 0.008 | 0.008 | 0.0 |
| hours_watched_per_week | -5.194 | -5.182 | -0.0 |
| hd_hours_per_week | 33.833 | 33.826 | 30.98 |
| sports_hours_per_week | 25.16 | 25.158 | 23.867 |
| channels_watched | 0.981 | 0.981 | 0.0 |
| support_calls_90d | -1.026 | -1.026 | -0.931 |

Lasso coefficients exactly zero: tenure_months, hours_watched_per_week, channels_watched

Stability of the hours_watched_per_week coefficient over five 80% subsamples of the training rows:

| index | LinearRegression | Ridge(alpha=30) |
|---|---|---|
| random_state=0 | -5.731 | 13.26 |
| random_state=1 | -1.712 | 15.554 |
| random_state=2 | -4.839 | 13.581 |
| random_state=3 | -7.736 | 13.024 |
| random_state=4 | -4.733 | 13.786 |

- LinearRegression: population std (ddof=0) 1.945, sample std (ddof=1) 2.175
- Ridge(alpha=30): population std (ddof=0) 0.896, sample std (ddof=1) 1.001

### C4. Revenue at risk

| subscriber_id | churn_probability | predicted_next_recharge_inr | revenue_at_risk_inr | segment_name | churned |
|---|---|---|---|---|---|
| TP00798 | 0.8176 | 973.55 | 796.0 | Premium Binge Watchers | 1 |
| TP02346 | 0.727 | 1012.06 | 735.79 | Premium Binge Watchers | 1 |
| TP02228 | 0.5828 | 1194.1 | 695.89 | Premium Binge Watchers | 1 |
| TP00923 | 0.5319 | 1298.76 | 690.81 | Premium Binge Watchers | 1 |
| TP00986 | 0.7046 | 908.66 | 640.2 | New Joiner At-Risk | 1 |
| TP00453 | 0.5758 | 1037.07 | 597.15 | New Joiner At-Risk | 1 |
| TP00061 | 0.6887 | 866.39 | 596.67 | New Joiner At-Risk | 1 |
| TP01620 | 0.6533 | 893.39 | 583.63 | New Joiner At-Risk | 1 |
| TP00188 | 0.6572 | 784.09 | 515.33 | Loyal Mainstream Viewers | 1 |
| TP02317 | 0.4429 | 1116.04 | 494.27 | Premium Binge Watchers | 1 |
| TP01548 | 0.3662 | 1320.75 | 483.71 | Premium Binge Watchers | 0 |
| TP01015 | 0.4021 | 1195.13 | 480.6 | Premium Binge Watchers | 0 |
| TP00834 | 0.6513 | 726.82 | 473.37 | New Joiner At-Risk | 1 |
| TP00447 | 0.4435 | 1059.25 | 469.76 | New Joiner At-Risk | 0 |
| TP02113 | 0.7454 | 621.59 | 463.35 | Loyal Mainstream Viewers | 1 |

Top 15 revenue at risk: INR 8,716.53; 12 of 15 actually churned (all 480 test subscribers: INR 63,005.13 at risk, base churn rate 21.5%).

