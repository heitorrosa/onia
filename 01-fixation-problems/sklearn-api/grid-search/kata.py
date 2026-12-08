"""Cross-validated hyperparameter search.

Grid-search a decision tree's max_depth and return
(best depth, best cross-validated score).

Syllabus: IOAI 2027 - Classical ML (model selection)
"""
import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier


def best_depth(X, y):
    # TODO: GridSearchCV(DecisionTreeClassifier(random_state=0),
    # param_grid={"max_depth": [1, 2, 3, 5]}, cv=3); fit; return
    # (search.best_params_["max_depth"], search.best_score_).
    raise NotImplementedError


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 3))
    y = (X[:, 0] > 0).astype(int)
    depth, score = best_depth(X, y)
    assert depth in [1, 2, 3, 5]
    assert score > 0.8
    print("ok")
