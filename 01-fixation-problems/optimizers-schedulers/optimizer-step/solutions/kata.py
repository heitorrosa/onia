"""One optimiser step on a quadratic, SGD vs Adam (solution)."""
import torch


def step_loss(optimizer_name, lr=0.1):
    x = torch.tensor([3.0], requires_grad=True)
    cls = {"sgd": torch.optim.SGD, "adam": torch.optim.Adam}[optimizer_name]
    opt = cls([x], lr=lr)
    loss = (x - 1) ** 2
    opt.zero_grad()
    loss.backward()
    opt.step()
    return x.item()


if __name__ == "__main__":
    assert abs(step_loss("sgd") - (3.0 - 0.1 * 4.0)) < 1e-6
    assert step_loss("adam") < 3.0
    print("ok")
