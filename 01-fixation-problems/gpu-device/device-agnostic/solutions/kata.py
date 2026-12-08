"""Device-agnostic code: run on GPU when available, else CPU (solution)."""
import torch


def pick_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_device(x):
    dev = pick_device()
    return x.to(dev), dev


if __name__ == "__main__":
    dev = pick_device()
    assert dev.type == ("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.ones(2, 3)
    moved, used = to_device(x)
    assert moved.device.type == dev.type and used == dev
    assert torch.equal(moved.cpu(), x)
    print("ok")
