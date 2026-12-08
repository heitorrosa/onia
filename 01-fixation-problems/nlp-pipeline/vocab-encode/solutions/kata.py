"""Build a vocabulary and round-trip text through it (solution)."""
from collections import Counter


def build_vocab(tokens):
    counts = Counter(tokens)
    ordered = sorted(counts, key=lambda t: (-counts[t], t))
    vocab = {"<unk>": 0}
    for token in ordered:
        vocab[token] = len(vocab)
    return vocab


def encode(tokens, vocab):
    return [vocab.get(t, 0) for t in tokens]


def decode(ids, vocab):
    inv = {i: t for t, i in vocab.items()}
    return [inv.get(i, "<unk>") for i in ids]


if __name__ == "__main__":
    vocab = build_vocab("a b a c b a".split())
    assert vocab == {"<unk>": 0, "a": 1, "b": 2, "c": 3}
    ids = encode(["a", "c", "z"], vocab)
    assert ids == [1, 3, 0]
    assert decode(ids, vocab) == ["a", "c", "<unk>"]
    print("ok")
