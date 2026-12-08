"""Learning-rate schedule with StepLR (solution)."""
import torch


def lr_history(step_size=2, gamma=0.5, epochs=5, base=0.1):
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=base)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=step_size, gamma=gamma)
    hist = []
    for _ in range(epochs):
        hist.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    return hist


if __name__ == "__main__":
    assert lr_history() == [0.1, 0.1, 0.05, 0.05, 0.025]
    print("ok")
