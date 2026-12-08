"""Compare a hand-written gradient with autograd (solution)."""
import torch


def grad_autograd(x):
    x = x.clone().requires_grad_(True)
    f = (x ** 3 + 2 * x).sum()
    f.backward()
    return x.grad


def grad_manual(x):
    return 3 * x ** 2 + 2


if __name__ == "__main__":
    x = torch.tensor([1.0, -2.0, 0.5])
    assert torch.allclose(grad_autograd(x), grad_manual(x))
    assert torch.allclose(grad_manual(x), torch.tensor([5.0, 14.0, 2.75]))
    print("ok")
