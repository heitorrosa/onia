"""Early stopping on a validation loss curve.

Return the epoch with the lowest loss seen before `patience` epochs
pass without improvement.

Syllabus: IOAI 2027 - Deep learning (training loop)
"""
def best_epoch(val_losses, patience=3):
    # TODO: track best index and a stale counter; break when stale >= patience.
    raise NotImplementedError


if __name__ == "__main__":
    assert best_epoch([5, 4, 3, 3.5, 3.2, 3.1, 3.0]) == 2
    assert best_epoch([1, 0.5, 0.6, 0.7, 0.8]) == 1
    assert best_epoch([1, 2, 3]) == 0
    print("ok")
