"""Dtype and device round-trips (solution)."""
import torch


def roundtrip(x):
    before = x.dtype
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = x.to(torch.float64).to(dev).cpu().to(torch.float32)
    return out, before, out.dtype


if __name__ == "__main__":
    x = torch.tensor([1, 2, 3], dtype=torch.int64)
    out, before, after = roundtrip(x)
    assert before == torch.int64 and after == torch.float32
    assert out.dtype == torch.float32 and out.device.type == "cpu"
    assert torch.allclose(out, x.float())
    print("ok")
