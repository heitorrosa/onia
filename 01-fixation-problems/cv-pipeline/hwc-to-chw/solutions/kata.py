"""Image tensor layout and normalization: HWC uint8 -> CHW float (solution)."""
import numpy as np


def to_chw(img):
    x = img.transpose(2, 0, 1).astype(np.float32) / 255.0
    return (x - 0.5) / 0.5


if __name__ == "__main__":
    out = to_chw(np.full((4, 5, 3), 255, dtype=np.uint8))
    assert out.shape == (3, 4, 5)
    assert out.dtype == np.float32
    assert np.allclose(out, 1.0)
    print("ok")
