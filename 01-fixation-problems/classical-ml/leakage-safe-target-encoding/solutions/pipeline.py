"""Reference solution: leakage-safe target encoding."""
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
    return pd.read_csv(path if path is not None else ROOT / "data" / "conversion.csv")


def smoothed_target_encode(df: pd.DataFrame, y, col: str, m: float = 10.0) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    prior = float(y.mean())
    grouped = pd.DataFrame({"cat": df[col].to_numpy(), "y": y}).groupby("cat")["y"]
    counts = grouped.count()
    means = grouped.mean()
    encoded = (counts * means + m * prior) / (counts + m)
    return encoded.to_dict()


def apply_encoding(mapping: dict[str, float], prior: float, values) -> np.ndarray:
    return np.asarray(pd.Series(values).map(mapping).fillna(prior), dtype=float)


def oof_encode(df: pd.DataFrame, y, col: str, n_splits: int = 5,
               seed: int = 0, m: float = 10.0) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    out = np.empty(len(df), dtype=float)
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train_idx, valid_idx in splitter.split(df):
        train = df.iloc[train_idx]
        mapping = smoothed_target_encode(train, y[train_idx], col, m)
        prior = float(y[train_idx].mean())
        out[valid_idx] = apply_encoding(mapping, prior, df.iloc[valid_idx][col])
    return out


def _fold_model(train: pd.DataFrame, y_train, valid: pd.DataFrame, m: float) -> np.ndarray:
    mapping = smoothed_target_encode(train, y_train, "city", m)
    prior = float(np.mean(y_train))

    def design(part: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({
            "age": part["age"].to_numpy(),
            "spend": part["spend"].to_numpy(),
            "city_enc": apply_encoding(mapping, prior, part["city"]),
            "region": part["region"].to_numpy(),
        })

    preprocess = ColumnTransformer([
        ("num", StandardScaler(), ["age", "spend", "city_enc"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["region"]),
    ])
    model = Pipeline([("preprocess", preprocess),
                      ("model", LogisticRegression(max_iter=1000))])
    model.fit(design(train), np.asarray(y_train))
    return model.predict_proba(design(valid))[:, 1]


def _collect_oof(df: pd.DataFrame, y, n_splits: int, seed: int, m: float | None) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    probs = np.empty(len(df), dtype=float)
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train_idx, valid_idx in splitter.split(df):
        train, valid = df.iloc[train_idx], df.iloc[valid_idx]
        if m is None:  # one-hot baseline
            preprocess = ColumnTransformer([
                ("num", StandardScaler(), ["age", "spend"]),
                ("cat", OneHotEncoder(handle_unknown="ignore"), ["city", "region"]),
            ])
            model = Pipeline([("preprocess", preprocess),
                              ("model", LogisticRegression(max_iter=1000))])
            model.fit(train[["age", "spend", "city", "region"]], y[train_idx])
            probs[valid_idx] = model.predict_proba(valid[["age", "spend", "city", "region"]])[:, 1]
        else:
            probs[valid_idx] = _fold_model(train, y[train_idx], valid, m)
    return probs


def cross_val_auc(df: pd.DataFrame, y, n_splits: int = 5,
                  seed: int = 0, m: float = 10.0) -> float:
    return float(roc_auc_score(np.asarray(y), _collect_oof(df, y, n_splits, seed, m)))


def one_hot_auc(df: pd.DataFrame, y, n_splits: int = 5, seed: int = 0) -> float:
    return float(roc_auc_score(np.asarray(y), _collect_oof(df, y, n_splits, seed, None)))


if __name__ == "__main__":
    data = load_data()
    target = data[TARGET]
    print({"target_encoding": cross_val_auc(data, target),
           "one_hot": one_hot_auc(data, target)})
