"""ROC-AUC by pairwise ranking, compared with sklearn.

AUC is the probability that a random positive outranks a random
negative (ties count 0.5).

Syllabus: IOAI 2027 - Evaluation (ranking metrics)
"""
import numpy as np
from sklearn.metrics import roc_auc_score


def auc(y_true, y_score):
    # TODO: split scores by class; count positive>negative pairs
    # (0.5 for ties); return the mean.
    raise NotImplementedError


if __name__ == "__main__":
    y = np.array([1, 0, 1, 0, 1])
    s = np.array([0.9, 0.1, 0.4, 0.4, 0.8])
    assert np.isclose(auc(y, s), roc_auc_score(y, s))
    print("ok")
