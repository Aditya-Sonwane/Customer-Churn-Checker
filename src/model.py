from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "bank_customers.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
MODEL_VERSION = 1   # bump when training changes, so old saved models are rebuilt

NUMERIC = ["age", "credit_score", "balance", "products"]
CATEGORICAL = ["country", "gender"]
BINARY = ["active_member"]
FEATURES = NUMERIC + CATEGORICAL + BINARY
TARGET = "churned"

# Risk bands on the estimated probability (about 20% of customers in the data leave).
LOW_CUT, HIGH_CUT = 0.15, 0.40


def load_data(path=DATA_PATH):
    return pd.read_csv(path)


def build_model(**params):
    """Scale the numbers so no measurement dominates the distance, one-hot encode the categories,
    then K-Nearest Neighbors. The scaler is inside the pipeline, so it never sees test data."""
    prep = ColumnTransformer([("num", StandardScaler(), NUMERIC),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
                              ("bin", "passthrough", BINARY)])
    return Pipeline([("prep", prep), ("knn", KNeighborsClassifier(**{"n_neighbors": 31, **params}))])


def risk_band(p):
    return "lower" if p < LOW_CUT else "higher" if p >= HIGH_CUT else "moderate"


def predict_customer(model, customer):
    """Returns the probability of leaving, and how many of the nearest past customers left."""
    row = pd.DataFrame([customer])[FEATURES]
    p = float(model.predict_proba(row)[0, 1])
    Z = model.named_steps["prep"].transform(row)
    knn = model.named_steps["knn"]
    idx = knn.kneighbors(Z, return_distance=False)[0]
    y = np.asarray(knn._y)[idx]
    return p, int(y.sum()), len(idx)
