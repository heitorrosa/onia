"""Pad variable-length sequences and build an attention mask.

Syllabus: IOAI 2027 - NLP (batching)
"""
import numpy as np


def pad_batch(seqs, pad=0):
    # TODO: right-pad to the longest; return (int array, bool mask,
    # mask True where a real token sits).
    raise NotImplementedError


if __name__ == "__main__":
    x, mask = pad_batch([[1, 2, 3], [4, 5], [6]])
    assert x.shape == (3, 3)
    assert x.tolist() == [[1, 2, 3], [4, 5, 0], [6, 0, 0]]
    assert mask.tolist() == [
        [True, True, True], [True, True, False], [True, False, False]
    ]
    print("ok")
