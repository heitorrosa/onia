"""A minimal nn.Module: a Linear layer with parameters.

Syllabus: IOAI 2027 - Deep learning (nn.Module)
"""
import torch
from torch import nn


class MyLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        # TODO: register weight (out, in) and bias (out) as nn.Parameter.

    def forward(self, x):
        # TODO: x @ weight.T + bias.
        raise NotImplementedError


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
