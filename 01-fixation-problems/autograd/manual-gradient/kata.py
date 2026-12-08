"""Compare a hand-written gradient with autograd.

f(x) = sum(x ** 3 + 2 * x), so f'(x) = 3 * x ** 2 + 2.

Syllabus: IOAI 2027 - Deep learning (autograd)
"""
import torch


def grad_autograd(x):
    # TODO: clone with requires_grad, compute f, backward, return x.grad.
    raise NotImplementedError


def grad_manual(x):
    # TODO: 3 * x ** 2 + 2.
    raise NotImplementedError


if __name__ == "__main__":
    x = torch.tensor([1.0, -2.0, 0.5])
    assert torch.allclose(grad_autograd(x), grad_manual(x))
    assert torch.allclose(grad_manual(x), torch.tensor([5.0, 14.0, 2.75]))
    print("ok")
