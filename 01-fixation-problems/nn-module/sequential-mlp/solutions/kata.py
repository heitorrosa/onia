"""Compose layers with nn.Sequential and count parameters (solution)."""
import torch
from torch import nn


def build_mlp(in_dim, hidden, out_dim):
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, out_dim)
    )


if __name__ == "__main__":
    mlp = build_mlp(4, 8, 2)
    assert isinstance(mlp, nn.Sequential)
    assert len(mlp) == 3
    assert mlp(torch.randn(5, 4)).shape == (5, 2)
    n = sum(p.numel() for p in mlp.parameters())
    assert n == (4 * 8 + 8) + (8 * 2 + 2)
    print("ok")
