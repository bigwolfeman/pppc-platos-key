"""Pointwise read path. In isolated mode only weights, activation vectors and output path are passed in."""

import sys
from pathlib import Path

import numpy as np


def states(path):
    with np.load(path, allow_pickle=False) as data:
        bits = data["bf16"]
    if bits.dtype.kind != "u" or bits.itemsize != 2 or bits.ndim != 3 or bits.shape[1:] != (2, 4096):
        raise ValueError("wrong BF16 input")
    x = (bits.astype(np.uint32) << 16).view(np.float32).astype("d").mean(1)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite states")
    return x


def read(w, x):
    if (
        w.shape != (3, 4097)
        or x.ndim != 2
        or x.shape[1] != 4096
        or not np.isfinite(w).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("shape or finiteness")
    gate, a, b = (x @ w[:, :-1].T + w[:, -1]).T
    return np.where(gate > 0, b, a)


if __name__ == "__main__":
    model, query, out = map(Path, sys.argv[1:])
    np.save(out, read(np.load(model, allow_pickle=False), states(query)), allow_pickle=False)
