"""No corpus, tokenizer or model dependencies. Load only trusted numeric archives."""

import argparse
from pathlib import Path

import numpy as np


def read(model, x):
    """x is one feature or a row-major batch from the exact declared parent interface."""
    v = np.asarray(x)
    if v.dtype.kind != "f" or v.ndim not in (1, 2) or v.shape[-1] != 4096 or not np.isfinite(v).all():
        raise ValueError("finite floating [4096] or [n,4096] required")
    mu, w, b = [model[k] for k in ("center", "weight", "bias")]
    if (mu.shape, w.shape, b.shape) != ((4096,), (4096, 4), (4,)) or any(
        a.dtype != w.dtype or a.dtype not in (np.float32, np.float64) or not np.isfinite(a).all() for a in (mu, w, b)
    ):
        raise ValueError("invalid reader")
    a = v.astype(w.dtype, copy=False) - mu
    s = np.linalg.norm(a, axis=-1, keepdims=True)
    if not np.isfinite(s).all():
        raise ValueError("norm overflow")
    values = a / np.maximum(s, 1.0e-12) @ w + b
    if not np.isfinite(values).all():
        raise ValueError("nonfinite read")
    return values


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("inputs", type=Path)
    args = p.parse_args()
    with np.load(args.model, allow_pickle=False) as m:
        margin = read(m, np.load(args.inputs, allow_pickle=False))
    print(" ".join(map(str, np.atleast_1d(margin.argmax(-1)).tolist())))


if __name__ == "__main__":
    main()
