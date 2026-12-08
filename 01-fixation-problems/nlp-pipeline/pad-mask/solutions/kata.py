"""Pad variable-length sequences and build an attention mask (solution)."""
import numpy as np


def pad_batch(seqs, pad=0):
    length = max(len(s) for s in seqs)
    x = np.full((len(seqs), length), pad, dtype=int)
    mask = np.zeros((len(seqs), length), dtype=bool)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = s
        mask[i, : len(s)] = True
    return x, mask


if __name__ == "__main__":
    x, mask = pad_batch([[1, 2, 3], [4, 5], [6]])
    assert x.shape == (3, 3)
    assert x.tolist() == [[1, 2, 3], [4, 5, 0], [6, 0, 0]]
    assert mask.tolist() == [
        [True, True, True], [True, True, False], [True, False, False]
    ]
    print("ok")
