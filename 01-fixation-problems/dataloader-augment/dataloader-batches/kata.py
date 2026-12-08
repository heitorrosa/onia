"""Batch a TensorDataset with DataLoader.

Syllabus: IOAI 2027 - Deep learning (data pipeline)
"""
import torch
from torch.utils.data import DataLoader, TensorDataset


def batch_stats(n=10, batch_size=4):
    # TODO: TensorDataset(arange(n).float(), arange(n).float() * 2);
    # DataLoader(batch_size=batch_size, shuffle=False);
    # return (len(loader), [tuple(x.shape) for x, _ in loader]).
    raise NotImplementedError


if __name__ == "__main__":
    batches, shapes = batch_stats()
    assert batches == 3
    assert shapes == [(4,), (4,), (2,)]
    print("ok")
