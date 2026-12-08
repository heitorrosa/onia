"""Image tensor layout and normalization: HWC uint8 -> CHW float.

Syllabus: IOAI 2027 - Computer vision (preprocessing)
"""
import numpy as np


def to_chw(img):
    # TODO: (H, W, 3) uint8 -> (3, H, W) float32 in [0, 1],
    # then normalise with mean = std = 0.5.
    raise NotImplementedError


if __name__ == "__main__":
    out = to_chw(np.full((4, 5, 3), 255, dtype=np.uint8))
    assert out.shape == (3, 4, 5)
    assert out.dtype == np.float32
    assert np.allclose(out, 1.0)
    print("ok")
