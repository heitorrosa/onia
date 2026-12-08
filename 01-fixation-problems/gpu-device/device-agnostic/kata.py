"""Device-agnostic code: run on GPU when available, else CPU.

Syllabus: IOAI 2027 - Deep learning (hardware / devices)
"""
import torch


def pick_device():
    # TODO: cuda if available else cpu.
    raise NotImplementedError


def to_device(x):
    # TODO: move x to pick_device(); return (moved, device).
    raise NotImplementedError


if __name__ == "__main__":
    dev = pick_device()
    assert dev.type == ("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.ones(2, 3)
    moved, used = to_device(x)
    assert moved.device.type == dev.type and used == dev
    assert torch.equal(moved.cpu(), x)
    print("ok")
