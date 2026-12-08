"""Deterministic augmentation with a seeded generator.

Syllabus: IOAI 2027 - Deep learning (data augmentation)
"""
import numpy as np


def random_flip(img, p, rng):
    # TODO: with probability p flip the last axis (return a copy),
    # otherwise return a copy unchanged.
    raise NotImplementedError


if __name__ == "__main__":
    img = np.arange(6).reshape(2, 3)
    assert np.array_equal(random_flip(img, 1.0, np.random.default_rng(0)), img[:, ::-1])
    assert np.array_equal(random_flip(img, 0.0, np.random.default_rng(0)), img)
    c = random_flip(img, 0.5, np.random.default_rng(0))
    d = random_flip(img, 0.5, np.random.default_rng(0))
    assert np.array_equal(c, d)
    print("ok")
