"""Batch a TensorDataset with DataLoader (solution)."""
import torch
from torch.utils.data import DataLoader, TensorDataset


def batch_stats(n=10, batch_size=4):
    ds = TensorDataset(torch.arange(n).float(), torch.arange(n).float() * 2)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    return len(loader), [tuple(x.shape) for x, _ in loader]


if __name__ == "__main__":
    batches, shapes = batch_stats()
    assert batches == 3
    assert shapes == [(4,), (4,), (2,)]
    print("ok")
