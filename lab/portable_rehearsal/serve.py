"""Standalone inference: frozen incoming pre-head states and one exported checkpoint, nothing else."""

import sys

import numpy as np


def states(path):
    with np.load(path, allow_pickle=False) as f:
        a = f["bf16"]
    if a.ndim != 2 or a.dtype.kind != "u" or a.dtype.itemsize != 2:
        raise ValueError("expected [N,D] BF16 bit patterns")
    x = (a.astype(np.uint32) << 16).view(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite feature")
    return x


def predict(path, x):
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != {"weight", "center"}:
            raise ValueError("not an inference checkpoint")
        w, mu = f["weight"], f["center"]
    if w.ndim != 3 or w.dtype != np.float32 or w.shape[-1] != 4 or mu.dtype != np.float64 or mu.shape != (len(w),):
        raise ValueError("invalid reader")
    x = np.asarray(x)
    if x.ndim != 2 or x.dtype.kind != "f" or x.shape[1] != len(w) or not all(np.isfinite(v).all() for v in (x, mu, w)):
        raise ValueError("invalid input")
    c = x.astype(np.float64) - mu
    norm = np.linalg.norm(c, axis=1, keepdims=True)
    if not np.isfinite(norm).all():
        raise ValueError("norm overflow")
    h = (c / np.maximum(norm, 1e-12)).astype(np.float32)
    scores = (h @ w.reshape(len(w), -1)).reshape(len(h), w.shape[1], 4)
    if not np.isfinite(scores).all():
        raise ValueError("invalid scores")
    return scores.argmax(2).T.astype("u1")


if __name__ == "__main__":
    checkpoint, features, out = sys.argv[1:]
    np.save(out, predict(checkpoint, states(features)), allow_pickle=False)
