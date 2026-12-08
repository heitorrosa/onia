"""Chain rule through a tiny computation graph.

y = (w @ x + b) ** 2, loss = y.mean(). Check hand-written gradients
against autograd.

Syllabus: IOAI 2027 - Deep learning (autograd)
"""
import torch


def grads(w, x, b):
    # TODO: forward, y.mean().backward(), return (w.grad, b.grad) detached.
    raise NotImplementedError


def grads_manual(w, x, b):
    # TODO: pre = w @ x + b; dpre = pre; return (outer(dpre, x), dpre).
    raise NotImplementedError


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
