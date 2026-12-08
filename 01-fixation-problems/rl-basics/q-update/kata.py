"""One Q-learning update and a greedy policy step.

Syllabus: IOAI 2027 - Reinforcement learning (value learning)
"""
def q_update(q, reward, lr, gamma=0.9, next_max=0.0):
    # TODO: q + lr * (reward + gamma * next_max - q).
    raise NotImplementedError


def greedy(q):
    # TODO: index of the maximum value.
    raise NotImplementedError


if __name__ == "__main__":
    assert abs(q_update(0.0, 1.0, 0.5) - 0.5) < 1e-9
    assert abs(q_update(0.5, 2.0, 0.5) - 1.25) < 1e-9
    assert abs(q_update(0.0, 0.0, 0.5, 0.9, 10.0) - 4.5) < 1e-9
    assert greedy([1.0, 3.0, 2.0]) == 1
    print("ok")
