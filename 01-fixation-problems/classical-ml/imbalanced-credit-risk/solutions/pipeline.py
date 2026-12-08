"""Reference solution: imbalanced credit-risk scoring."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "solutions" else HERE

NUMERIC = ["income", "debt_ratio", "age", "late_payments"]
CATEGORICAL = ["purpose", "employment"]
TARGET = "default"


def load_data(path: str | Path | None = None) -> pd.DataFrame:
    return pd.read_csv(path if path is not None else ROOT / "data" / "credit.csv")


def split_data(df: pd.DataFrame, test_size: float = 0.25, seed: int = 0):
    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def build_model(seed: int = 0) -> Pipeline:
    preprocess = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ])
    classifier = GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05, random_state=seed
    )
    return Pipeline([("preprocess", preprocess), ("model", classifier)])


def predict_proba(model, X: pd.DataFrame) -> np.ndarray:
    return np.asarray(model.predict_proba(X))[:, 1]


def choose_threshold(y_true, y_prob, cost_fn: float = 5.0, cost_fp: float = 1.0) -> float:
    y = np.asarray(y_true).astype(int)
    prob = np.asarray(y_prob, dtype=float)
    best_threshold, best_cost = 1.0, np.inf
    for threshold in np.unique(np.concatenate([prob, [1.0]])):
        positive = prob >= threshold
        false_positive = int(np.sum(positive & (y == 0)))
        false_negative = int(np.sum(~positive & (y == 1)))
        cost = cost_fn * false_negative + cost_fp * false_positive
        if cost < best_cost - 1e-12:
            best_threshold, best_cost = float(threshold), cost
    return best_threshold


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def evaluate(y_true, y_prob, threshold: float,
             cost_fn: float = 5.0, cost_fp: float = 1.0) -> dict:
    y = np.asarray(y_true).astype(int)
    prob = np.asarray(y_prob, dtype=float)
    positive = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, positive, labels=[0, 1]).ravel()
    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    return {
        "pr_auc": float(average_precision_score(y, prob)),
        "roc_auc": float(roc_auc_score(y, prob)),
        "brier": float(brier_score_loss(y, prob)),
        "precision": precision,
        "recall": recall,
        "f1": _safe_ratio(2 * precision * recall, precision + recall),
        "predicted_positive_rate": float(positive.mean()),
        "expected_cost": float(cost_fn * fn + cost_fp * fp),
    }


def run(seed: int = 0) -> dict:
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df, seed=seed)
    model = build_model(seed).fit(X_train, y_train)
    prob = predict_proba(model, X_test)
    threshold = choose_threshold(y_test, prob)
    return {"threshold": threshold, **evaluate(y_test, prob, threshold)}


if __name__ == "__main__":
    print(run())
