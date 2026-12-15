"""Fabricated two-action smoke example; no model weights or local data needed."""

import tempfile
from pathlib import Path

import numpy as np

from .memory import Reader
from .store import Store


def demo(folder):
    key = "demo/explicit-action-and-context-v1"
    store = Store(folder, key)

    def alternatives(context):
        return np.array([[1.0, context], [-1.0, -context]])

    good = [(alternatives(1), [1, 0]), (alternatives(-1), [0, 1])]
    store.observe(1, good, verified=True)
    candidate = store.stage()

    def choices(shadow=False):
        reader = Reader.load(store.reader_path(candidate=shadow), key)
        return [int(reader.score(alternatives(c)).argmax()) for c in (0.5, -0.5)]

    if choices(True) != [0, 1] or store.reader_path() is not None:
        raise ValueError("unexpected first candidate")
    store.promote(candidate)
    print("first reader", choices())
    # Deliberate fixture: a conflicting batch, illustrating that the API cannot establish truth by itself.
    store.observe(2, [(x, r[::-1]) for x, r in good] * 2, verified=True)
    new = store.stage()
    print("second candidate", choices(True), "still serving", choices())
    store.promote(new)
    print("after deliberate test switch", choices())
    store.rollback()
    print("restored from disk", choices())
    return choices()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        demo(Path(d))
