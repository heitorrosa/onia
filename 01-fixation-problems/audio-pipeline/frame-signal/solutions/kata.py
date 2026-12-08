"""Frame a waveform into overlapping windows (solution)."""
import numpy as np


def frames(signal, frame_len, hop):
    n = 1 + (len(signal) - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + hop * np.arange(n)[:, None]
    return signal[idx]


if __name__ == "__main__":
    f = frames(np.arange(10), 4, 2)
    assert f.shape == (4, 4)
    assert np.array_equal(f[0], [0, 1, 2, 3])
    assert np.array_equal(f[1], [2, 3, 4, 5])
    print("ok")
