"""Learning-rate schedule with StepLR.

Syllabus: IOAI 2027 - Deep learning (schedulers)
"""
import torch


def lr_history(step_size=2, gamma=0.5, epochs=5, base=0.1):
    # TODO: dummy Parameter + SGD(lr=base) + StepLR(step_size, gamma);
    # per epoch record the current lr, then scheduler.step().
    raise NotImplementedError


if __name__ == "__main__":
    assert lr_history() == [0.1, 0.1, 0.05, 0.05, 0.025]
    print("ok")
