"""Broadcasting, reshape and permute in torch.

Syllabus: IOAI 2027 - Deep learning (tensors)
"""
import torch


def normalize_rows(x):
    # TODO: per-row mean/std with keepdim=True; guard zero std.
    raise NotImplementedError


def to_heads(x, heads=3):
    # TODO: (b, s, d) -> (b, s, heads, d // heads) -> permute to
    # (b, heads, s, d // heads).
    raise NotImplementedError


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
