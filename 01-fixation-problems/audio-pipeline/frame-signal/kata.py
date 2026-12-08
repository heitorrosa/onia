"""Frame a waveform into overlapping windows.

Syllabus: IOAI 2027 - Audio (feature extraction)
"""
import numpy as np


def frames(signal, frame_len, hop):
    # TODO: n_frames = 1 + (len - frame_len) // hop (drop the tail);
    # return the (n_frames, frame_len) window matrix.
    raise NotImplementedError


if __name__ == "__main__":
    f = frames(np.arange(10), 4, 2)
    assert f.shape == (4, 4)
    assert np.array_equal(f[0], [0, 1, 2, 3])
    assert np.array_equal(f[1], [2, 3, 4, 5])
    print("ok")
