"""Plain-python checker for the tabular churn baseline.

Usage (from this exercise folder):
    python tests/check.py            # checks solutions/pipeline.py
    python tests/check.py --starter  # checks pipeline.py (the starter)
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

EX = Path(__file__).resolve().parents[1]


def load_candidate(starter: bool):
    path = EX / "pipeline.py" if starter else EX / "solutions" / "pipeline.py"
    if not path.exists():
        sys.exit(f"missing candidate: {path}")
    spec = importlib.util.spec_from_file_location("candidate_churn", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["candidate_churn"] = module
    spec.loader.exec_module(module)
    return module, path


def check(module) -> None:
    df = module.load_data()
    assert isinstance(df, pd.DataFrame), "load_data must return a DataFrame"
    assert df.shape == (800, 6), f"unexpected shape {df.shape}"
    assert set(module.NUMERIC + module.CATEGORICAL + [module.TARGET]) <= set(df.columns)
    assert set(df[module.TARGET].unique()) <= {0, 1}, "target must be binary"
    assert df["monthly_charges"].isna().any(), "dataset must keep its NaN column"

    X_train, X_test, y_train, y_test = module.split_data(df)
    assert len(X_train) == 560 and len(X_test) == 240, "expected a 70/30 split"
    assert len(y_train) == 560 and len(y_test) == 240
    assert set(X_train.columns) == set(module.NUMERIC + module.CATEGORICAL)
    assert not set(X_train.index) & set(X_test.index), "train/test indices overlap"
    assert abs(y_train.mean() - y_test.mean()) < 0.06, "split is not stratified"
    assert X_train["monthly_charges"].isna().any(), "split must keep NaN values"

    pipeline = module.build_pipeline()
    assert isinstance(pipeline, Pipeline), "build_pipeline must return a Pipeline"
    assert any(isinstance(step, ColumnTransformer) for _, step in pipeline.steps), \
        "pipeline must contain a ColumnTransformer"
    fitted = pipeline.fit(X_train, y_train)
    predictions = fitted.predict(X_test)
    probabilities = fitted.predict_proba(X_test)[:, 1]
    assert predictions.shape == (240,)
    assert probabilities.shape == (240,)
    assert np.all((probabilities >= 0) & (probabilities <= 1))

    report = module.evaluate(fitted, X_test, y_test)
    assert set(report) == {"accuracy", "roc_auc", "confusion"}, f"keys: {set(report)}"
    confusion = np.asarray(report["confusion"])
    assert confusion.shape == (2, 2), "confusion must be 2x2"
    assert confusion.sum() == 240, "confusion must cover every test row"
    assert 0.0 <= report["accuracy"] <= 1.0
    assert 0.0 <= report["roc_auc"] <= 1.0
    assert abs(report["accuracy"] - (predictions == y_test).mean()) < 1e-9

    result = module.fit_evaluate()
    assert result["accuracy"] > 0.75, f"accuracy too low: {result['accuracy']:.3f}"
    assert result["roc_auc"] > 0.80, f"roc_auc too low: {result['roc_auc']:.3f}"
    assert np.asarray(result["confusion"]).sum() == 240
    assert module.fit_evaluate()["accuracy"] == result["accuracy"], "not deterministic"

    # edge case: unseen category must not crash (handle_unknown="ignore")
    X_unseen = X_test.copy()
    X_unseen["contract"] = "platinum"
    fitted.predict(X_unseen)

    print("PASS tabular-churn-baseline")
    print(f"  accuracy={result['accuracy']:.4f} roc_auc={result['roc_auc']:.4f}")
    print(f"  confusion={result['confusion']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--starter", action="store_true")
    args = parser.parse_args()
    candidate, path = load_candidate(args.starter)
    print(f"checking {path}")
    check(candidate)
