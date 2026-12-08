"""A hand-written gradient descent loop for linear regression.

Syllabus: IOAI 2027 - Deep learning (training loop)
"""
import torch


def fit(X, y, lr=0.1, steps=300):
    # TODO: w = zeros(d, requires_grad=True), b = zeros(1, requires_grad=True);
    # loop: pred = X @ w + b; loss = ((pred - y) ** 2).mean(); zero_grad;
    # backward; with no_grad(): w -= lr * w.grad; b -= lr * b.grad.
    # Return (w.detach(), b.detach(), loss.item()).
    raise NotImplementedError


if __name__ == "__main__":
    torch.manual_seed(0)
    X = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]])
    y = 2 * X[:, 0] - 3 * X[:, 1] + 1
    w, b, loss = fit(X, y)
    assert torch.allclose(w, torch.tensor([2.0, -3.0]), atol=0.1)
    assert torch.allclose(b, torch.tensor([1.0]), atol=0.1)
    assert loss < 0.01
    print("ok")
