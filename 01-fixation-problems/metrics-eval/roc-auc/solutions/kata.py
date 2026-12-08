"""ROC-AUC by pairwise ranking, compared with sklearn (solution)."""
import numpy as np
from sklearn.metrics import roc_auc_score


def auc(y_true, y_score):
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    total = 0.0
    for p in pos:
        for n in neg:
            total += 1.0 if p > n else 0.5 if p == n else 0.0
    return total / (len(pos) * len(neg))


if __name__ == "__main__":
    y = np.array([1, 0, 1, 0, 1])
    s = np.array([0.9, 0.1, 0.4, 0.4, 0.8])
    assert np.isclose(auc(y, s), roc_auc_score(y, s))
    print("ok")
