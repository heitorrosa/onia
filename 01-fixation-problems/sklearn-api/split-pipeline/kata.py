"""Train/test split and a scaling + classification pipeline.

Split 80/20 with a fixed seed, fit StandardScaler + LogisticRegression
as a Pipeline, and return (pipeline, test accuracy).

Syllabus: IOAI 2027 - Classical ML (sklearn API)
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_and_score(X, y):
    # TODO: split(test_size=0.2, random_state=0, stratify=y);
    # Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))]);
    # fit on train, return (pipe, pipe.score(test)).
    raise NotImplementedError


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (50, 2)), rng.normal(4, 1, (50, 2))])
    y = np.array([0] * 50 + [1] * 50)
    pipe, acc = build_and_score(X, y)
    assert acc > 0.95
    assert len(pipe.named_steps) == 2
    assert hasattr(pipe, "predict_proba")
    print("ok")
