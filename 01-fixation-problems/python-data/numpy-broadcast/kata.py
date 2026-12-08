"""Column-standardize a matrix with broadcasting.

Given X of shape (n, d), return (X - mean) / std computed per column,
where mean/std keep shape (1, d) so numpy broadcasts them across rows.
Use ddof=0 and replace a zero std with 1.

Syllabus: IOAI 2027 - Python & data (numpy broadcasting)
"""
import numpy as np


def standardize(X):
    # TODO: mean/std with axis=0, keepdims=True; guard zero std; broadcast.
    raise NotImplementedError


if __name__ == "__main__":
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    Z = standardize(X)
    assert Z.shape == X.shape
    assert np.allclose(Z.mean(axis=0), 0.0)
    assert np.allclose(Z.std(axis=0), 1.0)
    assert np.allclose(standardize(np.array([[1.0], [1.0]])), 0.0)
    print("ok")
