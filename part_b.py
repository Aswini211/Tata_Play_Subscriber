"""Part B: churn model.

Train set fits everything, validation picks models and thresholds, test is used once at the end.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import CATEGORICAL, FEATURES, LEAKY, NUMERIC, TARGET, build_model_table
from report import Report

COST_FN, COST_FP = 1200, 300  # missed churner, unneeded offer
THRESHOLDS = np.round(np.arange(0.10, 0.90 + 1e-9, 0.05), 2)
OUT = "outputs"
rep = Report(os.path.join(OUT, "reports", "part_b.md"))


def make_preprocessor(numeric=NUMERIC, categorical=CATEGORICAL):
    """Impute + scale numbers, impute + one-hot categories."""
    num = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)])


def make_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    """Preprocessor + model."""
    return Pipeline([("prep", make_preprocessor(numeric, categorical)), ("model", model)])


def churn_metrics(y_true, y_pred):
    """Accuracy and churn-class precision / recall / F1."""
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0)}


def cost(y_true, y_pred):
    """1200 per missed churner + 300 per unneeded offer."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return COST_FN * fn + COST_FP * fp


def main():
    """Run Part B."""
    subs = pd.read_csv("data/clean/subscribers.csv")
    rech = pd.read_csv("data/clean/recharges.csv")
    table = build_model_table(subs, rech)

    # B1
    rep("### B1. Class balance")
    rep()
    n_churn = int(table[TARGET].sum())
    rep(f"{n_churn} of {len(table):,} subscribers churned ({n_churn / len(table) * 100:.2f}%); "
        f"{len(table) - n_churn:,} stayed ({(1 - n_churn / len(table)) * 100:.2f}%).")
    rep()

    # B2: table, split, leakage
    rep("### B2. Modelling table and split")
    rep()
    rep(f"recency_days missing for {int(table['recency_days'].isna().sum())} subscribers; "
        f"{len(NUMERIC)} numeric + {len(CATEGORICAL)} categorical features.")
    rep()
    X = table[["subscriber_id"] + FEATURES + LEAKY]
    y = table[TARGET]
    X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=42)
    split = pd.DataFrame({"set": ["train", "validation", "test"],
                          "rows": [len(X_train), len(X_val), len(X_test)],
                          "churners": [int(y_train.sum()), int(y_val.sum()), int(y_test.sum())]})
    rep.table(split)

    # leakage experiment
    leak_rows = []
    for name, num, cat in [("with leakage columns", NUMERIC + ["next_cycle_recharge_inr"], CATEGORICAL + ["closure_request_logged"]),
                           ("without leakage columns", NUMERIC, CATEGORICAL)]:
        p = make_pipeline(RandomForestClassifier(n_estimators=100, random_state=42), num, cat)
        p.fit(X_train, y_train)
        m = churn_metrics(y_val, p.predict(X_val))
        leak_rows.append({"random forest": name, "val accuracy": round(m["accuracy"], 3), "val churn F1": round(m["f1"], 3)})
    rep("Leakage experiment (validation set):")
    rep()
    rep.table(pd.DataFrame(leak_rows))
    X_train, X_val, X_test = X_train[["subscriber_id"] + FEATURES], X_val[["subscriber_id"] + FEATURES], X_test[["subscriber_id"] + FEATURES]

    # B3: preprocessing
    rep("### B3. Preprocessing fitted on training rows only")
    rep()
    pre = make_preprocessor().fit(X_train)
    names = pre.get_feature_names_out()
    med_age = pre.named_transformers_["num"].named_steps["imputer"].statistics_[NUMERIC.index("age")]
    scaler_mean = pre.named_transformers_["num"].named_steps["scaler"].mean_[NUMERIC.index("tenure_months")]
    def dense(a):
        """Sparse or dense -> dense array."""
        return np.asarray(a.toarray() if hasattr(a, "toarray") else a, dtype=float)
    no_nan = all(not np.isnan(dense(pre.transform(d))).any() for d in (X_train, X_val, X_test))
    rep(f"output columns: {len(names)}; learned median age: {med_age:.1f}; "
        f"scaler mean tenure_months (train): {scaler_mean:.2f} vs full-data mean {table['tenure_months'].mean():.2f}; "
        f"no missing value after transform on train/val/test: {no_nan}")
    rep()
    assert no_nan

    # B4: baseline and simple models
    rep("### B4. Baseline, simple models and overfitting (validation set)")
    rep()
    rows = []
    base = make_pipeline(DummyClassifier(strategy="most_frequent")).fit(X_train, y_train)
    models = {
        "majority baseline (always stays)": base,
        "logistic regression": make_pipeline(LogisticRegression(max_iter=1000)).fit(X_train, y_train),
        "decision tree (unrestricted)": make_pipeline(DecisionTreeClassifier(random_state=42)).fit(X_train, y_train),
        "random forest (default, 100 trees)": make_pipeline(RandomForestClassifier(n_estimators=100, random_state=42)).fit(X_train, y_train),
    }
    for name, p in models.items():
        m = churn_metrics(y_val, p.predict(X_val))
        rows.append({"model": name, "train accuracy": round(accuracy_score(y_train, p.predict(X_train)), 3),
                     "val accuracy": round(m["accuracy"], 3), "val precision": round(m["precision"], 3),
                     "val recall": round(m["recall"], 3), "val F1": round(m["f1"], 3)})
    rep.table(pd.DataFrame(rows))

    sweep = []
    for d in range(1, 11):
        p = make_pipeline(DecisionTreeClassifier(max_depth=d, random_state=42)).fit(X_train, y_train)
        sweep.append({"max_depth": d, "train accuracy": round(accuracy_score(y_train, p.predict(X_train)), 3),
                      "val churn F1": round(f1_score(y_val, p.predict(X_val)), 3)})
    sweep = pd.DataFrame(sweep)
    rep("Decision-tree depth sweep:")
    rep()
    rep.table(sweep)
    best_depth = sweep.loc[sweep["val churn F1"].idxmax()]
    rep(f"best validation F1 at depth {int(best_depth['max_depth'])} ({best_depth['val churn F1']:.3f})")
    rep()

    # B5: grid search
    rep("### B5. Cross-validated tuning (training rows only)")
    rep()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grids = {
        "logistic regression": (make_pipeline(LogisticRegression(max_iter=1000)),
                                {"model__C": [0.01, 0.1, 1, 10, 100]}),
        "random forest": (make_pipeline(RandomForestClassifier(random_state=42)),
                          {"model__n_estimators": [50, 100, 150], "model__max_depth": [3, 4, 5, 6, 8],
                           "model__max_features": [3, 4, 5]}),
    }
    tuned, rows = {}, []
    for name, (pipe, grid) in grids.items():
        gs = GridSearchCV(pipe, grid, scoring="f1", cv=cv, n_jobs=-1).fit(X_train, y_train)
        n_comb = len(gs.cv_results_["params"])
        i = gs.best_index_
        tuned[name] = gs.best_estimator_
        rows.append({"model": name, "combinations": n_comb, "model fits": n_comb * cv.get_n_splits(),
                     "best params": ", ".join(f"{k.replace('model__', '')}={v}" for k, v in gs.best_params_.items()),
                     "best mean CV F1": round(gs.best_score_, 3), "CV F1 std": round(gs.cv_results_["std_test_score"][i], 3)})
        if name == "logistic regression":
            lr_scores = pd.DataFrame({"C": [p["model__C"] for p in gs.cv_results_["params"]],
                                      "mean CV F1": np.round(gs.cv_results_["mean_test_score"], 3),
                                      "std": np.round(gs.cv_results_["std_test_score"], 3)})
    rep.table(pd.DataFrame(rows))
    rep("Logistic regression CV F1 for every C:")
    rep()
    rep.table(lr_scores)

    # B6: threshold on validation, then test once
    rep("### B6. Cost-based threshold (validation) and one test evaluation")
    rep()
    curves, chosen = {}, {}
    for name, p in tuned.items():
        proba = p.predict_proba(X_val)[:, 1]
        curves[name] = [cost(y_val, (proba >= t).astype(int)) for t in THRESHOLDS]
        k = int(np.argmin(curves[name]))
        chosen[name] = (float(THRESHOLDS[k]), int(curves[name][k]))
    curve_df = pd.DataFrame({"threshold": THRESHOLDS, **{f"{n} val cost (INR)": c for n, c in curves.items()}})
    rep("Validation cost curve:")
    rep()
    rep.table(curve_df, floatfmt=".2f")
    for name, (t, c) in chosen.items():
        rep(f"- {name}: cheapest validation threshold {t:.2f}, validation cost INR {c:,}")
    rep()
    selected = min(chosen, key=lambda n: chosen[n][1])
    rep(f"Selected by validation cost: **{selected}** (threshold {chosen[selected][0]:.2f}).")
    rep()

    n_test_churn = int(y_test.sum())
    no_action, offer_all = COST_FN * n_test_churn, COST_FP * int((y_test == 0).sum())
    rows, test_eval = [], {}
    for name, p in tuned.items():
        t = chosen[name][0]
        pred = (p.predict_proba(X_test)[:, 1] >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        m = churn_metrics(y_test, pred)
        c = cost(y_test, pred)
        test_eval[name] = (m, c)
        rows.append({"model": name, "threshold": t, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                     "precision": round(m["precision"], 3), "recall": round(m["recall"], 3), "F1": round(m["f1"], 3),
                     "cost (INR)": f"{c:,}", "% of no-action": f"{c / no_action * 100:.1f}%"})
    rows.append({"model": "no action", "cost (INR)": f"{no_action:,}", "% of no-action": "100.0%"})
    rows.append({"model": "offer everybody", "cost (INR)": f"{offer_all:,}", "% of no-action": f"{offer_all / no_action * 100:.1f}%"})
    rep("Test set (used once):")
    rep()
    rep.table(pd.DataFrame(rows))
    m, c = test_eval[selected]
    bars = {"cost <= 60% of no-action (INR {:,.0f})".format(0.6 * no_action): c <= 0.6 * no_action,
            "recall >= 0.55": m["recall"] >= 0.55, "F1 >= 0.50": m["f1"] >= 0.50}
    rep(f"Selected model on test: cost INR {c:,} ({c / no_action * 100:.1f}% of no-action), recall {m['recall']:.3f}, F1 {m['f1']:.3f} -> "
        + "; ".join(f"{k}: {'PASS' if v else 'FAIL'}" for k, v in bars.items()))
    rep()

    # B7: explain, save, score
    rep("### B7. Explain, persist and score")
    rep()
    rf = tuned["random forest"]
    imp = pd.Series(rf.named_steps["model"].feature_importances_, index=rf.named_steps["prep"].get_feature_names_out())
    rep("Top 5 random-forest feature importances:")
    rep()
    rep.table(imp.sort_values(ascending=False).head(5).round(3).rename("importance").rename_axis("feature"), index=True)
    lr = tuned["logistic regression"]
    coef = pd.Series(lr.named_steps["model"].coef_[0], index=lr.named_steps["prep"].get_feature_names_out())
    rep("Logistic-regression coefficients (standardised numeric features):")
    rep()
    rep.table(coef[[f"num__{c}" for c in NUMERIC]].round(3).rename("coefficient").rename_axis("feature"), index=True)

    model = tuned[selected]
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "churn_model.joblib")
    joblib.dump(model, path)
    reloaded = joblib.load(path)
    p_orig, p_new = model.predict_proba(X_test)[:, 1], reloaded.predict_proba(X_test)[:, 1]
    same = np.array_equal(p_orig, p_new) and np.array_equal(p_orig >= chosen[selected][0], p_new >= chosen[selected][0])
    rep(f"Saved {path}; reloaded pipeline reproduces the test probabilities and predictions exactly: {same}")
    rep()
    assert same
    with open(os.path.join(OUT, "churn_model_meta.json"), "w") as f:
        json.dump({"model": selected, "threshold": chosen[selected][0], "validation_cost_inr": chosen[selected][1],
                   "features": FEATURES}, f, indent=2)

    scores = pd.DataFrame({"subscriber_id": X_test["subscriber_id"].values, "churn_probability": p_orig,
                           "churned": y_test.values})
    scores.to_csv(os.path.join(OUT, "test_scores.csv"), index=False)
    rep(f"Wrote outputs/test_scores.csv ({len(scores)} rows; columns {', '.join(scores.columns)}).")
    rep.save()


if __name__ == "__main__":
    main()
