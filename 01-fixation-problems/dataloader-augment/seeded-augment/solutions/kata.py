"""Deterministic augmentation with a seeded generator (solution)."""
import numpy as np


def random_flip(img, p, rng):
    if rng.random() < p:
        return img[:, ::-1].copy()
    return img.copy()


if __name__ == "__main__":
    img = np.arange(6).reshape(2, 3)
    assert np.array_equal(random_flip(img, 1.0, np.random.default_rng(0)), img[:, ::-1])
    assert np.array_equal(random_flip(img, 0.0, np.random.default_rng(0)), img)
    c = random_flip(img, 0.5, np.random.default_rng(0))
    d = random_flip(img, 0.5, np.random.default_rng(0))
    assert np.array_equal(c, d)
    print("ok")
