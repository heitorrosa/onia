"""Starter: leakage-safe target encoding.

Replace every TODO. `python tests/check.py --starter` checks this file.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "solutions" else HERE

TARGET = "converted"


def load_data(path: str | Path | None = None) -> pd.DataFrame:
    # TODO: read ROOT / "data" / "conversion.csv" when path is None.
    raise NotImplementedError


def smoothed_target_encode(df: pd.DataFrame, y, col: str, m: float = 10.0) -> dict[str, float]:
    # TODO: prior = mean(y); per category (n_c*mean_c + m*prior)/(n_c+m).
    raise NotImplementedError


def apply_encoding(mapping: dict[str, float], prior: float, values) -> np.ndarray:
    # TODO: map values, unseen -> prior, return float array.
    raise NotImplementedError


def oof_encode(df: pd.DataFrame, y, col: str, n_splits: int = 5,
               seed: int = 0, m: float = 10.0) -> np.ndarray:
    # TODO: KFold(shuffle=True, random_state=seed); encode each validation fold
    # with a mapping built only on its training fold. Keep df row order.
    raise NotImplementedError


def _fold_model(train: pd.DataFrame, y_train, valid: pd.DataFrame, m: float) -> np.ndarray:
    # TODO (helper): encode city on `train`, fit preprocess+LogisticRegression,
    # return predict_proba(valid)[:, 1].
    raise NotImplementedError


def cross_val_auc(df: pd.DataFrame, y, n_splits: int = 5,
                  seed: int = 0, m: float = 10.0) -> float:
    # TODO: collect out-of-fold probabilities from _fold_model, return roc_auc_score.
    raise NotImplementedError


def one_hot_auc(df: pd.DataFrame, y, n_splits: int = 5, seed: int = 0) -> float:
    # TODO: same CV, but OneHotEncoder on [city, region] and StandardScaler on
    # [age, spend]; return ROC-AUC.
    raise NotImplementedError


if __name__ == "__main__":
    data = load_data()
    target = data[TARGET]
    print({"target_encoding": cross_val_auc(data, target),
           "one_hot": one_hot_auc(data, target)})
