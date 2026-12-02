"""Part C: K-means segments, spend model and revenue at risk."""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from report import Report

OUT = "outputs"
SEG_COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
FINAL_K = 4
VIEWING = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
SPEND_X = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
           "sports_hours_per_week", "channels_watched", "support_calls_90d"]
SPEND_Y = "next_cycle_recharge_inr"
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
NEW_SUB = {"tenure_months": 4, "hours_watched_per_week": 15, "monthly_recharge_inr": 520}
rep = Report(os.path.join(OUT, "reports", "part_c.md"))

ACTIONS = {
    "Premium Binge Watchers": "Protect the high-value base: priority technician visits, early access to new HD/sports packs.",
    "New Joiner At-Risk": "Onboarding call in the first 6 months, auto-renew setup and a free add-on trial to build the habit.",
    "Budget Light Viewers": "Keep the price right: steer to Basic plans and remind before each recharge, avoid costly offers.",
    "Loyal Mainstream Viewers": "Reward loyalty and upsell: HD upgrade or an extra add-on pack at a loyalty price.",
}


def name_segments(profile):
    """Name clusters: top recharge = Premium, top churn = At-Risk, then by hours."""
    names = {}
    premium = profile["mean_monthly_recharge_inr"].idxmax()
    at_risk = profile.drop(index=premium)["churn_rate"].idxmax()
    names[premium], names[at_risk] = "Premium Binge Watchers", "New Joiner At-Risk"
    rest = profile.drop(index=[premium, at_risk]).sort_values("mean_hours_per_week")
    names[rest.index[0]], names[rest.index[1]] = "Budget Light Viewers", "Loyal Mainstream Viewers"
    return names


def clustering(subs):
    """C1 + C2: K sweep, profiles, and the new-subscriber check."""
    rep("### C1. K-means on tenure, weekly hours and monthly recharge")
    rep()
    scaler = StandardScaler().fit(subs[SEG_COLS])
    X = scaler.transform(subs[SEG_COLS])
    rows, models = [], {}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        models[k] = km
        rows.append({"K": k, "inertia": round(km.inertia_, 1), "silhouette": round(silhouette_score(X, km.labels_), 3)})
    sweep = pd.DataFrame(rows)
    sweep["inertia drop vs K-1"] = (-sweep["inertia"].diff()).round(1)
    rep.table(sweep)

    rep(f"### C2. Profile of the chosen K = {FINAL_K}")
    rep()
    km = models[FINAL_K]
    seg = subs.assign(segment_id=km.labels_)
    profile = seg.groupby("segment_id").agg(size=("subscriber_id", "size"),
                                            mean_tenure_months=("tenure_months", "mean"),
                                            mean_hours_per_week=("hours_watched_per_week", "mean"),
                                            mean_monthly_recharge_inr=("monthly_recharge_inr", "mean"),
                                            churn_rate=("churned", "mean"))
    names = name_segments(profile)
    profile.insert(0, "segment_name", profile.index.map(names))
    profile["action"] = profile["segment_name"].map(ACTIONS)
    shown = profile.copy()
    for c in ("mean_tenure_months", "mean_hours_per_week"):
        shown[c] = shown[c].round(1)
    shown["mean_monthly_recharge_inr"] = shown["mean_monthly_recharge_inr"].round(0).astype(int)
    shown["churn_rate"] = (shown["churn_rate"] * 100).round(1).astype(str) + "%"
    rep.table(shown, index=True)

    # assign the new subscriber by hand
    x_raw = np.array([[NEW_SUB[c] for c in SEG_COLS]], dtype=float)
    x_scaled = (x_raw - scaler.mean_) / scaler.scale_
    dists = np.sqrt(((km.cluster_centers_ - x_scaled) ** 2).sum(axis=1))
    nearest = int(np.argmin(dists))
    predicted = int(km.predict(scaler.transform(pd.DataFrame(x_raw, columns=SEG_COLS)))[0])
    rep(f"New subscriber {NEW_SUB} scaled by hand to {np.round(x_scaled[0], 3).tolist()}")
    rep()
    rep.table(pd.DataFrame({"segment_id": range(FINAL_K), "segment_name": [names[i] for i in range(FINAL_K)],
                            "euclidean distance": np.round(dists, 3)}).sort_values("euclidean distance"))
    rep(f"Nearest centroid by hand: segment {nearest} ({names[nearest]}) at {dists[nearest]:.3f}; "
        f"kmeans.predict gives segment {predicted}; agree: {nearest == predicted}")
    rep()
    assert nearest == predicted

    segments = pd.DataFrame({"subscriber_id": subs["subscriber_id"], "segment_id": km.labels_,
                             "segment_name": [names[i] for i in km.labels_]})
    segments.to_csv(os.path.join(OUT, "segments.csv"), index=False)
    rep(f"Wrote outputs/segments.csv ({len(segments):,} rows).")
    rep()
    return segments


def spend_model(subs):
    """C3: correlations, Linear / Ridge / Lasso, stability test."""
    rep("### C3. Collinearity and the next-cycle spend model")
    rep()
    corr = subs[VIEWING].corr()
    rep("Correlation matrix of the viewing columns:")
    rep()
    rep.table(corr.round(3), index=True)
    pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(VIEWING) for b in VIEWING[i + 1:]]
    pairs = pd.DataFrame(pairs, columns=["feature 1", "feature 2", "correlation"]).sort_values("correlation", ascending=False)
    pairs["|r| > 0.9"] = pairs["correlation"].abs() > 0.9
    pairs["correlation"] = pairs["correlation"].round(3)
    rep.table(pairs)

    stay = subs[subs["churned"] == 0]
    X_tr, X_te, y_tr, y_te = train_test_split(stay[SPEND_X], stay[SPEND_Y], test_size=0.2, random_state=42)
    rep(f"Spend model data: {len(stay):,} subscribers who stayed -> {len(X_tr):,} train / {len(X_te):,} test rows")
    rep()
    pipes = {"LinearRegression": Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])}
    rows, fitted = [], {}
    cv_r2 = cross_val_score(pipes["LinearRegression"], X_tr, y_tr, cv=5, scoring="r2").mean()
    fitted["LinearRegression"] = pipes["LinearRegression"].fit(X_tr, y_tr)
    best_alpha = {"LinearRegression": None}
    cvs = {"LinearRegression": cv_r2}
    for name, model in [("Ridge", Ridge()), ("Lasso", Lasso(max_iter=10000))]:
        gs = GridSearchCV(Pipeline([("scaler", StandardScaler()), ("model", model)]), {"model__alpha": ALPHAS},
                          cv=5, scoring="r2").fit(X_tr, y_tr)
        fitted[name], best_alpha[name], cvs[name] = gs.best_estimator_, gs.best_params_["model__alpha"], gs.best_score_
    for name, p in fitted.items():
        pred = p.predict(X_te)
        rows.append({"model": name, "best alpha": best_alpha[name] if best_alpha[name] is not None else "-",
                     "CV R2": round(cvs[name], 4), "test R2": round(r2_score(y_te, pred), 4),
                     "test MAE": round(mean_absolute_error(y_te, pred), 2),
                     "test RMSE": round(float(np.sqrt(mean_squared_error(y_te, pred))), 2)})
    rep.table(pd.DataFrame(rows))

    coefs = pd.DataFrame({n: p.named_steps["model"].coef_ for n, p in fitted.items()}, index=SPEND_X).round(3)
    rep("Coefficients on standardised features:")
    rep()
    rep.table(coefs, index=True)
    zeros = [f for f, c in zip(SPEND_X, fitted["Lasso"].named_steps["model"].coef_) if c == 0]
    rep(f"Lasso coefficients exactly zero: {', '.join(zeros)}")
    rep()

    rep("Stability of the hours_watched_per_week coefficient over five 80% subsamples of the training rows:")
    rep()
    stab = {"LinearRegression": [], "Ridge(alpha=30)": []}
    i_h = SPEND_X.index("hours_watched_per_week")
    for k in range(5):
        sub = X_tr.sample(frac=0.8, random_state=k)
        ys = y_tr.loc[sub.index]
        for n, m in [("LinearRegression", LinearRegression()), ("Ridge(alpha=30)", Ridge(alpha=30))]:
            p = Pipeline([("scaler", StandardScaler()), ("model", m)]).fit(sub, ys)
            stab[n].append(p.named_steps["model"].coef_[i_h])
    st = pd.DataFrame(stab, index=[f"random_state={k}" for k in range(5)]).round(3)
    rep.table(st, index=True)
    for n, v in stab.items():
        rep(f"- {n}: population std (ddof=0) {np.std(v, ddof=0):.3f}, sample std (ddof=1) {np.std(v, ddof=1):.3f}")
    rep()
    joblib.dump(fitted["Ridge"], os.path.join(OUT, "spend_model.joblib"))
    return fitted["Ridge"]


def revenue_at_risk(subs, segments, ridge):
    """C4: churn prob x predicted spend, top 15."""
    rep("### C4. Revenue at risk")
    rep()
    scores = pd.read_csv(os.path.join(OUT, "test_scores.csv"))
    df = scores.merge(subs[["subscriber_id"] + SPEND_X], on="subscriber_id").merge(segments, on="subscriber_id")
    df["predicted_next_recharge_inr"] = ridge.predict(df[SPEND_X])
    df["revenue_at_risk_inr"] = df["churn_probability"] * df["predicted_next_recharge_inr"]
    top = (df.sort_values("revenue_at_risk_inr", ascending=False).head(15)
             [["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr", "segment_name", "churned"]]
             .round({"predicted_next_recharge_inr": 2, "revenue_at_risk_inr": 2}))
    top.to_csv(os.path.join(OUT, "retention_priority.csv"), index=False)  # keep full precision for copilot check
    rep.table(top.round({"churn_probability": 4}))
    rep(f"Top 15 revenue at risk: INR {top['revenue_at_risk_inr'].sum():,.2f}; {int(top['churned'].sum())} of 15 actually churned "
        f"(all 480 test subscribers: INR {df['revenue_at_risk_inr'].sum():,.2f} at risk, base churn rate {df['churned'].mean() * 100:.1f}%).")
    rep()


def main():
    """Run Part C."""
    os.makedirs(OUT, exist_ok=True)
    subs = pd.read_csv("data/clean/subscribers.csv")
    segments = clustering(subs)
    ridge = spend_model(subs)
    revenue_at_risk(subs, segments, ridge)
    rep.save()


if __name__ == "__main__":
    main()
