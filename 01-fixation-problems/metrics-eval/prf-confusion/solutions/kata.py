"""Precision, recall and F1 from a confusion matrix (solution)."""
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score


def prf(y_true, y_pred):
    cm = np.zeros((2, 2), dtype=int)
    for t, q in zip(y_true, y_pred):
        cm[t, q] += 1
    tp, fn = cm[1, 1], cm[1, 0]
    fp = cm[0, 1]
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


if __name__ == "__main__":
    y_true = np.array([1, 1, 0, 0, 1, 0, 1, 0])
    y_pred = np.array([1, 0, 0, 0, 1, 1, 1, 0])
    p, r, f = prf(y_true, y_pred)
    assert np.isclose(p, precision_score(y_true, y_pred))
    assert np.isclose(r, recall_score(y_true, y_pred))
    assert np.isclose(f, f1_score(y_true, y_pred))
    print("ok")
