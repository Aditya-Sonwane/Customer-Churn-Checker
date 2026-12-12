import json
import warnings

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from src.model import (FEATURES, HIGH_CUT, LOW_CUT, METRICS_PATH, MODEL_PATH, MODEL_VERSION, TARGET,
                       build_model, load_data, risk_band)

SEED = 42
GRID = {"knn__n_neighbors": [11, 21, 31, 41, 51, 71, 101, 151],
        "knn__p": [1, 2]}   # uniform voting: distance weighting makes a training point vote for itself
TOLERANCE = 0.002   # among settings this close to the best CV AUC, prefer the smoothest (largest K)


def lr_model():
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.compose import ColumnTransformer
    from src.model import BINARY, CATEGORICAL, NUMERIC
    prep = ColumnTransformer([("num", StandardScaler(), NUMERIC),
                              ("cat", OneHotEncoder(), CATEGORICAL), ("bin", "passthrough", BINARY)])
    return Pipeline([("prep", prep), ("lr", LogisticRegression(max_iter=1000))])


def main():
    warnings.filterwarnings("ignore")
    df = load_data()
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    scoring = {"acc": "accuracy", "auc": "roc_auc"}

    reference = {"Always answer 'stays'": DummyClassifier(strategy="most_frequent"),
                 "Logistic regression": lr_model(),
                 "KNN with K=1": build_model(n_neighbors=1)}
    comparison = {}
    for name, m in reference.items():
        r = cross_validate(m, X_tr, y_tr, cv=cv, scoring=scoring, return_train_score=True, n_jobs=-1)
        comparison[name] = {"cv_accuracy": float(r["test_acc"].mean()), "cv_auc": float(r["test_auc"].mean()),
                            "train_accuracy": float(r["train_acc"].mean())}
        print(name, {k: round(v, 3) for k, v in comparison[name].items()})

    gs = GridSearchCV(build_model(), GRID, cv=cv, scoring=scoring, refit=False,
                      return_train_score=True, n_jobs=-1).fit(X_tr, y_tr)
    res = gs.cv_results_
    best_auc = res["mean_test_auc"].max()
    ok = [i for i in range(len(res["params"])) if res["mean_test_auc"][i] >= best_auc - TOLERANCE]
    i = max(ok, key=lambda j: (res["params"][j]["knn__n_neighbors"], res["mean_test_auc"][j]))
    params = {k.split("__")[1]: v for k, v in res["params"][i].items()}
    print("selected", params)

    best = build_model(**params).fit(X_tr, y_tr)
    p_te, p_tr = best.predict_proba(X_te)[:, 1], best.predict_proba(X_tr)[:, 1]
    bands = np.array([risk_band(v) for v in p_te])
    band_table = {b: {"share_of_people": float((bands == b).mean()),
                      "actual_churn_rate": float(y_te[bands == b].mean())} for b in ("lower", "moderate", "higher")}
    flagged = bands != "lower"
    test = {"accuracy": float(accuracy_score(y_te, p_te >= 0.5)),
            "majority_accuracy": float(1 - y_te.mean()), "auc": float(roc_auc_score(y_te, p_te)),
            "train_accuracy": float(accuracy_score(y_tr, p_tr >= 0.5)),
            "train_auc": float(roc_auc_score(y_tr, p_tr)),
            "recall_flagged": float(flagged[y_te == 1].mean()),
            "flagged_share": float(flagged.mean())}
    print(test, band_table)

    final = build_model(**params).fit(X, y)   # refit on all customers for the app
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps({
        "version": MODEL_VERSION, "params": params, "comparison": comparison,
        "cv_auc": float(res["mean_test_auc"][i]), "cv_accuracy": float(res["mean_test_acc"][i]),
        "cv_train_accuracy": float(res["mean_train_acc"][i]), "test": test, "bands": band_table,
        "rows": len(df), "test_rows": len(X_te), "churn_rate": float(y.mean()),
        "thresholds": {"low": LOW_CUT, "high": HIGH_CUT},
        "feature_stats": {c: {"min": float(X[c].min()), "max": float(X[c].max()), "median": float(X[c].median())}
                          for c in ["age", "credit_score", "balance", "products"]}}, indent=2))


if __name__ == "__main__":
    main()
