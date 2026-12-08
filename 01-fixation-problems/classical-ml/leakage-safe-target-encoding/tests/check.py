"""Plain-python checker for leakage-safe target encoding.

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
from sklearn.model_selection import KFold

EX = Path(__file__).resolve().parents[1]


def load_candidate(starter: bool):
    path = EX / "pipeline.py" if starter else EX / "solutions" / "pipeline.py"
    if not path.exists():
        sys.exit(f"missing candidate: {path}")
    spec = importlib.util.spec_from_file_location("candidate_te", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["candidate_te"] = module
    spec.loader.exec_module(module)
    return module, path


def check(module) -> None:
    df = module.load_data()
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (2400, 5), f"unexpected shape {df.shape}"
    assert df["city"].nunique() > 100
    y = df[module.TARGET].to_numpy(dtype=float)

    # smoothing formula on a toy frame
    toy = pd.DataFrame({"city": ["a", "a", "b", "c"]})
    toy_y = np.array([1.0, 0.0, 1.0, 0.0])
    enc = module.smoothed_target_encode(toy, toy_y, "city", m=2.0)
    assert set(enc) == {"a", "b", "c"}
    assert abs(enc["a"] - 0.5) < 1e-9
    assert abs(enc["b"] - 2 / 3) < 1e-9
    assert abs(enc["c"] - 1 / 3) < 1e-9
    huge = module.smoothed_target_encode(toy, toy_y, "city", m=1e9)
    assert max(abs(v - 0.5) for v in huge.values()) < 1e-3, "large m must shrink to prior"

    mapped = module.apply_encoding({"a": 0.9}, prior=0.25, values=["a", "zzz"])
    assert np.allclose(mapped, [0.9, 0.25]), "unseen category must fall back to prior"

    # out-of-fold encoding must equal a mapping rebuilt from the other folds
    n_splits, seed, m = 4, 1, 10.0
    oof = module.oof_encode(df, y, "city", n_splits=n_splits, seed=seed, m=m)
    assert oof.shape == (len(df),)
    assert np.all(np.isfinite(oof))
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train_idx, valid_idx in splitter.split(df):
        train, prior = df.iloc[train_idx], y[train_idx].mean()
        stats = pd.DataFrame({"c": train["city"], "y": y[train_idx]}).groupby("c")["y"]
        expected = {c: (n * mu + m * prior) / (n + m)
                    for c, n, mu in zip(stats.count().index,
                                       stats.count().to_numpy(),
                                       stats.mean().to_numpy())}
        want = df.iloc[valid_idx]["city"].map(expected).fillna(prior).to_numpy()
        assert np.allclose(oof[valid_idx], want), "fold encoding leaked its own labels"

    naive = df["city"].map(module.smoothed_target_encode(df, y, "city", m)).to_numpy()
    assert not np.allclose(oof, naive), "OOF encoding must differ from full-data encoding"

    te_auc = module.cross_val_auc(df, y)
    oh_auc = module.one_hot_auc(df, y)
    assert 0.0 <= te_auc <= 1.0 and 0.0 <= oh_auc <= 1.0
    assert te_auc > 0.72, f"target-encoding AUC too low: {te_auc:.3f}"
    assert te_auc > oh_auc - 0.03, f"target encoding ({te_auc:.3f}) lost to one-hot ({oh_auc:.3f})"
    assert module.cross_val_auc(df, y) == te_auc, "not deterministic"

    print("PASS leakage-safe-target-encoding")
    print(f"  target_encoding_auc={te_auc:.4f} one_hot_auc={oh_auc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--starter", action="store_true")
    args = parser.parse_args()
    candidate, path = load_candidate(args.starter)
    print(f"checking {path}")
    check(candidate)
