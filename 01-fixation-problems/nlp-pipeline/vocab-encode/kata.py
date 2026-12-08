"""Build a vocabulary and round-trip text through it.

Syllabus: IOAI 2027 - NLP (tokenization)
"""
def build_vocab(tokens):
    # TODO: {"<unk>": 0} then tokens by descending frequency, ties by token.
    raise NotImplementedError


def encode(tokens, vocab):
    # TODO: ids, unknown -> 0.
    raise NotImplementedError


def decode(ids, vocab):
    # TODO: invert vocab, ids -> tokens, unknown id -> "<unk>".
    raise NotImplementedError


if __name__ == "__main__":
    vocab = build_vocab("a b a c b a".split())
    assert vocab == {"<unk>": 0, "a": 1, "b": 2, "c": 3}
    ids = encode(["a", "c", "z"], vocab)
    assert ids == [1, 3, 0]
    assert decode(ids, vocab) == ["a", "c", "<unk>"]
    print("ok")
