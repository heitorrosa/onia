"""A minimal nn.Module: a Linear layer with parameters (solution)."""
import torch
from torch import nn


class MyLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

    def forward(self, x):
        return x @ self.weight.T + self.bias


if __name__ == "__main__":
    layer = MyLinear(3, 2)
    params = dict(layer.named_parameters())
    assert set(params) == {"weight", "bias"}
    assert params["weight"].shape == (2, 3)
    assert params["bias"].shape == (2,)
    out = layer(torch.ones(4, 3))
    assert out.shape == (4, 2)
    assert torch.allclose(out[0], layer.weight.sum(1) + layer.bias)
    print("ok")
