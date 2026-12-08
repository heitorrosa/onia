"""Chain rule through a tiny computation graph (solution)."""
import torch


def grads(w, x, b):
    y = (w @ x + b) ** 2
    y.mean().backward()
    return w.grad.detach().clone(), b.grad.detach().clone()


def grads_manual(w, x, b):
    pre = w @ x + b
    dpre = pre
    return torch.outer(dpre, x), dpre


if __name__ == "__main__":
    torch.manual_seed(0)
    w = torch.randn(2, 3, requires_grad=True)
    x = torch.randn(3)
    b = torch.randn(2, requires_grad=True)
    gw, gb = grads(w, x, b)
    mw, mb = grads_manual(w.detach(), x, b.detach())
    assert torch.allclose(gw, mw, atol=1e-6)
    assert torch.allclose(gb, mb, atol=1e-6)
    print("ok")
