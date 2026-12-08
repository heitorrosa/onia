"""Reference solution: tabular churn baseline."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "solutions" else HERE

NUMERIC = ["tenure", "monthly_charges", "support_calls"]
CATEGORICAL = ["contract", "internet"]
TARGET = "churn"


def load_data(path: str | Path | None = None) -> pd.DataFrame:
    return pd.read_csv(path if path is not None else ROOT / "data" / "churn.csv")


def split_data(df: pd.DataFrame, test_size: float = 0.3, seed: int = 0):
    X = df[NUMERIC + CATEGORICAL]
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def build_pipeline(seed: int = 0) -> Pipeline:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("num", numeric, NUMERIC),
        ("cat", categorical, CATEGORICAL),
    ])
    model = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, random_state=seed
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def evaluate(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
    }


def fit_evaluate(seed: int = 0) -> dict:
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df, seed=seed)
    model = build_pipeline(seed).fit(X_train, y_train)
    return evaluate(model, X_test, y_test)


if __name__ == "__main__":
    print(fit_evaluate())
