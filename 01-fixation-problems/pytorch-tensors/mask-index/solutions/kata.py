"""Boolean masking and scatter one-hot in torch (solution)."""
import torch


def keep_positive(x):
    return x[x > 0]


def one_hot(idx, n):
    out = torch.zeros(idx.numel(), n)
    out.scatter_(1, idx.unsqueeze(1), 1.0)
    return out


if __name__ == "__main__":
    x = torch.tensor([[-1.0, 2.0], [3.0, -4.0]])
    assert torch.equal(keep_positive(x), torch.tensor([2.0, 3.0]))
    oh = one_hot(torch.tensor([0, 2, 1]), 3)
    assert oh.shape == (3, 3)
    assert torch.equal(oh.argmax(dim=1), torch.tensor([0, 2, 1]))
    assert torch.allclose(oh.sum(dim=1), torch.ones(3))
    print("ok")
