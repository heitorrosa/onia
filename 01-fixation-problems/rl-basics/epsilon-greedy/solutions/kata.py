"""Epsilon-greedy action selection with a seeded RNG (solution)."""
import numpy as np


def epsilon_greedy(q, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(len(q)))
    return int(np.argmax(q))


if __name__ == "__main__":
    q = np.array([0.1, 0.9, 0.3, 0.7])
    rng = np.random.default_rng(0)
    assert epsilon_greedy(q, 0.0, rng) == 1
    acts = [epsilon_greedy(q, 1.0, rng) for _ in range(100)]
    assert len(set(acts)) == 4
    print("ok")
