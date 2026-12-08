"""Convolution output-shape arithmetic, checked with torch.

Syllabus: IOAI 2027 - Computer vision (CNN)
"""
import torch
from torch import nn


def conv_out(h, w, k, s=1, p=0):
    # TODO: floor((n + 2p - k) / s) + 1 for each spatial dim.
    raise NotImplementedError


if __name__ == "__main__":
    h, w = conv_out(32, 28, 3, 1, 1)
    assert (h, w) == (32, 28)
    y = nn.Conv2d(3, 8, 3, stride=1, padding=1)(torch.randn(2, 3, 32, 28))
    assert y.shape == (2, 8, h, w)
    print("ok")
