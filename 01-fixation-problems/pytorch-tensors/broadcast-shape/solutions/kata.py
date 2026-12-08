"""Broadcasting, reshape and permute in torch (solution)."""
import torch


def normalize_rows(x):
    mean = x.mean(dim=1, keepdim=True)
    std = x.std(dim=1, keepdim=True, unbiased=False)
    std = torch.where(std == 0, torch.ones_like(std), std)
    return (x - mean) / std


def to_heads(x, heads=3):
    b, s, d = x.shape
    return x.reshape(b, s, heads, d // heads).permute(0, 2, 1, 3)


if __name__ == "__main__":
    x = torch.tensor([[1.0, 2.0, 3.0], [2.0, 2.0, 2.0]])
    z = normalize_rows(x)
    assert z.shape == x.shape
    assert torch.allclose(z[0].mean(), torch.tensor(0.0))
    assert torch.allclose(z[1], torch.zeros(3))
    y = torch.arange(2 * 4 * 6).reshape(2, 4, 6)
    h = to_heads(y)
    assert h.shape == (2, 3, 4, 2)
    assert torch.equal(h[0, 1, 2], y[0, 2, 2:4])
    print("ok")
