"""Plain-python checker for imbalanced credit-risk scoring.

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

EX = Path(__file__).resolve().parents[1]


def load_candidate(starter: bool):
    path = EX / "pipeline.py" if starter else EX / "solutions" / "pipeline.py"
    if not path.exists():
        sys.exit(f"missing candidate: {path}")
    spec = importlib.util.spec_from_file_location("candidate_credit", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["candidate_credit"] = module
    spec.loader.exec_module(module)
    return module, path


def check(module) -> None:
    df = module.load_data()
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (4000, 7), f"unexpected shape {df.shape}"
    assert df[module.TARGET].mean() < 0.15, "target must be imbalanced"
    assert df["income"].isna().any()

    # exact threshold on a toy case
    toy_y = [0, 0, 1, 1]
    toy_p = [0.1, 0.4, 0.6, 0.9]
    assert abs(module.choose_threshold(toy_y, toy_p) - 0.6) < 1e-9, "wrong cost-optimal threshold"
    assert 0.0 <= module.choose_threshold([0, 1], [0.0, 0.0]) <= 1.0

    X_train, X_test, y_train, y_test = module.split_data(df)
    assert len(X_train) == 3000 and len(X_test) == 1000
    assert not set(X_train.index) & set(X_test.index)
    assert abs(y_train.mean() - y_test.mean()) < 0.02, "split is not stratified"

    model = module.build_model().fit(X_train, y_train)
    prob = module.predict_proba(model, X_test)
    assert prob.shape == (1000,)
    assert np.all((prob >= 0) & (prob <= 1))
    assert len(np.unique(prob)) > 10, "model is degenerate"

    threshold = module.choose_threshold(y_test, prob)
    report = module.evaluate(y_test, prob, threshold)
    assert set(report) == {"pr_auc", "roc_auc", "brier", "precision", "recall",
                           "f1", "predicted_positive_rate", "expected_cost"}
    assert all(np.isfinite(v) for v in report.values()), f"non-finite metric: {report}"
    assert report["pr_auc"] > 0.20, f"pr_auc too low: {report['pr_auc']:.3f}"
    assert report["roc_auc"] > 0.75, f"roc_auc too low: {report['roc_auc']:.3f}"
    assert report["brier"] < 0.10, f"poorly calibrated: brier={report['brier']:.3f}"
    assert report["recall"] > 0.40, f"misses too many defaults: recall={report['recall']:.3f}"
    assert report["f1"] > 0.30, f"f1 too low: {report['f1']:.3f}"
    assert 0.02 < report["predicted_positive_rate"] < 0.40
    at_half = module.evaluate(y_test, prob, 0.5)
    assert report["expected_cost"] <= at_half["expected_cost"], "cost tuning did not beat 0.5"

    result = module.run()
    assert 0.0 < result["threshold"] < 1.0
    assert result["expected_cost"] <= at_half["expected_cost"]
    again = module.run()
    assert again["threshold"] == result["threshold"] and again["pr_auc"] == result["pr_auc"], \
        "not deterministic"

    # zero-denominator edge cases must return 0.0, not nan
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        no_predicted = module.evaluate([0, 0, 1], [0.2, 0.3, 0.4], 0.9)
        no_real_positive = module.evaluate([0, 0, 0], [0.2, 0.3, 0.4], 0.1)
        all_positive = module.evaluate([1, 1], [0.6, 0.7], 0.5)
    assert no_predicted["precision"] == 0.0 and no_predicted["recall"] == 0.0
    assert no_predicted["f1"] == 0.0
    assert no_real_positive["precision"] == 0.0
    assert all_positive["recall"] == 1.0

    print("PASS imbalanced-credit-risk")
    print(f"  threshold={result['threshold']:.4f} pr_auc={result['pr_auc']:.4f} "
          f"roc_auc={result['roc_auc']:.4f} brier={result['brier']:.4f} "
          f"f1={result['f1']:.3f} cost={result['expected_cost']:.0f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--starter", action="store_true")
    args = parser.parse_args()
    candidate, path = load_candidate(args.starter)
    print(f"checking {path}")
    check(candidate)
