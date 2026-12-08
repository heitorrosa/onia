"""Starter: tabular churn baseline.

Replace every TODO. Run `python tests/check.py --starter` until the checker
stops raising, then `python tests/check.py` for the reference solution.
"""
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
    # TODO: read ROOT / "data" / "churn.csv" when path is None, else pd.read_csv(path).
    raise NotImplementedError


def split_data(df: pd.DataFrame, test_size: float = 0.3, seed: int = 0):
    # TODO: stratified train_test_split on TARGET.
    # Return X_train, X_test, y_train, y_test (X = NUMERIC + CATEGORICAL).
    raise NotImplementedError


def build_pipeline(seed: int = 0) -> Pipeline:
    # TODO: ColumnTransformer with
    #   NUMERIC     -> SimpleImputer(strategy="median") + StandardScaler()
    #   CATEGORICAL -> SimpleImputer(strategy="most_frequent") + OneHotEncoder(handle_unknown="ignore")
    # then RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=seed).
    raise NotImplementedError


def evaluate(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    # TODO: return {"accuracy": float, "roc_auc": float, "confusion": list[list[int]]}
    # with confusion_matrix(labels=[0, 1]).
    raise NotImplementedError


def fit_evaluate(seed: int = 0) -> dict:
    # TODO: load_data -> split_data -> build_pipeline(seed).fit(train) -> evaluate(test).
    raise NotImplementedError


if __name__ == "__main__":
    print(fit_evaluate())
