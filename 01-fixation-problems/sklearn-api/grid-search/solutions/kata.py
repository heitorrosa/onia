"""Cross-validated hyperparameter search (solution)."""
import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier


def best_depth(X, y):
    search = GridSearchCV(
        DecisionTreeClassifier(random_state=0),
        param_grid={"max_depth": [1, 2, 3, 5]},
        cv=3,
    )
    search.fit(X, y)
    return search.best_params_["max_depth"], search.best_score_


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 3))
    y = (X[:, 0] > 0).astype(int)
    depth, score = best_depth(X, y)
    assert depth in [1, 2, 3, 5]
    assert score > 0.8
    print("ok")
