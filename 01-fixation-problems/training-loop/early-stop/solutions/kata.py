"""Early stopping on a validation loss curve (solution)."""
def best_epoch(val_losses, patience=3):
    best = 0
    stale = 0
    for epoch in range(1, len(val_losses)):
        if val_losses[epoch] < val_losses[best]:
            best = epoch
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    return best


if __name__ == "__main__":
    assert best_epoch([5, 4, 3, 3.5, 3.2, 3.1, 3.0]) == 2
    assert best_epoch([1, 0.5, 0.6, 0.7, 0.8]) == 1
    assert best_epoch([1, 2, 3]) == 0
    print("ok")
