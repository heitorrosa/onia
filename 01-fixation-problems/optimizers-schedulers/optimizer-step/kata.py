"""One optimiser step on a quadratic, SGD vs Adam.

Syllabus: IOAI 2027 - Deep learning (optimizers)
"""
import torch


def step_loss(optimizer_name, lr=0.1):
    # TODO: x = tensor([3.0], requires_grad=True); optimiser = SGD or Adam;
    # minimising (x - 1) ** 2 for one step; return x.item().
    raise NotImplementedError


if __name__ == "__main__":
    assert abs(step_loss("sgd") - (3.0 - 0.1 * 4.0)) < 1e-6
    assert step_loss("adam") < 3.0
    print("ok")
