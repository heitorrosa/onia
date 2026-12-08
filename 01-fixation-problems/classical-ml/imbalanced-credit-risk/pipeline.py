"""Starter: imbalanced credit-risk scoring.

Replace every TODO. `python tests/check.py --starter` checks this file.
"""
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
    # TODO: read ROOT / "data" / "credit.csv" when path is None.
    raise NotImplementedError


def split_data(df: pd.DataFrame, test_size: float = 0.25, seed: int = 0):
    # TODO: stratified train_test_split; X = NUMERIC + CATEGORICAL, y = TARGET.
    raise NotImplementedError


def build_model(seed: int = 0) -> Pipeline:
    # TODO: ColumnTransformer (median+scale numerics, frequent+one-hot cats)
    # + GradientBoostingClassifier(n_estimators=200, max_depth=3,
    #   learning_rate=0.05, random_state=seed).
    raise NotImplementedError


def predict_proba(model, X: pd.DataFrame) -> np.ndarray:
    # TODO: positive-class probability, shape (len(X),).
    raise NotImplementedError


def choose_threshold(y_true, y_prob, cost_fn: float = 5.0, cost_fp: float = 1.0) -> float:
    # TODO: scan unique probs + 1.0, minimise cost_fn*FN + cost_fp*FP,
    # ties -> smallest threshold.
    raise NotImplementedError


def evaluate(y_true, y_prob, threshold: float,
             cost_fn: float = 5.0, cost_fp: float = 1.0) -> dict:
    # TODO: return pr_auc, roc_auc, brier, precision, recall, f1,
    # predicted_positive_rate, expected_cost. Guard zero denominators.
    raise NotImplementedError


def run(seed: int = 0) -> dict:
    # TODO: load -> split -> fit -> predict_proba -> choose_threshold ->
    # {"threshold": t, **evaluate(...)}.
    raise NotImplementedError


if __name__ == "__main__":
    print(run())
