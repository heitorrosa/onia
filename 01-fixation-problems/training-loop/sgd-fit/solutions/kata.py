"""A hand-written gradient descent loop for linear regression (solution)."""
import torch


def fit(X, y, lr=0.1, steps=300):
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    loss = None
    for _ in range(steps):
        pred = X @ w + b
        loss = ((pred - y) ** 2).mean()
        loss.backward()
        with torch.no_grad():
            w -= lr * w.grad
            b -= lr * b.grad
            w.grad.zero_()
            b.grad.zero_()
    return w.detach(), b.detach(), loss.item()


if __name__ == "__main__":
    torch.manual_seed(0)
    X = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]])
    y = 2 * X[:, 0] - 3 * X[:, 1] + 1
    w, b, loss = fit(X, y)
    assert torch.allclose(w, torch.tensor([2.0, -3.0]), atol=0.1)
    assert torch.allclose(b, torch.tensor([1.0]), atol=0.1)
    assert loss < 0.01
    print("ok")
