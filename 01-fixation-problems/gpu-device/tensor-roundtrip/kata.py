"""Dtype and device round-trips.

Syllabus: IOAI 2027 - Deep learning (hardware / devices)
"""
import torch


def roundtrip(x):
    # TODO: remember x.dtype; cast float64 -> device -> cpu float32.
    # Return (result, dtype_before, dtype_after).
    raise NotImplementedError


if __name__ == "__main__":
    x = torch.tensor([1, 2, 3], dtype=torch.int64)
    out, before, after = roundtrip(x)
    assert before == torch.int64 and after == torch.float32
    assert out.dtype == torch.float32 and out.device.type == "cpu"
    assert torch.allclose(out, x.float())
    print("ok")
