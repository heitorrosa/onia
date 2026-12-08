"""Precision, recall and F1 from a confusion matrix.

Build the 2x2 matrix with numpy, derive the positive-class metrics,
and check them against sklearn.

Syllabus: IOAI 2027 - Evaluation (classification metrics)
"""
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score


def prf(y_true, y_pred):
    # TODO: 2x2 confusion matrix (rows=true, cols=pred); tp, fp, fn;
    # return (precision, recall, f1).
    raise NotImplementedError


if __name__ == "__main__":
    y_true = np.array([1, 1, 0, 0, 1, 0, 1, 0])
    y_pred = np.array([1, 0, 0, 0, 1, 1, 1, 0])
    p, r, f = prf(y_true, y_pred)
    assert np.isclose(p, precision_score(y_true, y_pred))
    assert np.isclose(r, recall_score(y_true, y_pred))
    assert np.isclose(f, f1_score(y_true, y_pred))
    print("ok")
