"""One observed bit, no task labels. See README.md for the fixed update and assumptions."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np


def _finite(x, shape):
    a = np.asarray(x)
    if a.shape != shape or a.dtype.kind != "f" or not np.isfinite(a).all():
        raise ValueError(f"expected finite floating array of shape {shape}")
    return a


def _atomic(path, **values):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            np.savez(f, **values)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def _update(weights, v, action, bit):
    """No global intercept. A failure is evidence against the chosen action, not proof for any other."""
    d, r, k = weights.shape
    z = (v @ weights.reshape(d, -1)).reshape(r, k).astype(np.float64)
    e = np.exp(z - z.max(axis=1, keepdims=True))
    p = e / e.sum(1, keepdims=True)
    sel = np.arange(r), action
    pa = p[sel]
    p[sel] -= 1
    scale = np.where(bit, 1.0, -pa / np.maximum(1 - pa, 1.0e-12))
    weights -= v[:, None, None] * (scale[:, None] * p).astype(np.float32)[None]


class Writer:
    """Synchronous. One row shared by independent replica policies; replicas never exchange outcomes."""

    def __init__(self, width=4096, replicas=1, chunk=256, passes=8):
        if any(type(v) is not int or v < 1 for v in (width, replicas, chunk, passes)):
            raise ValueError("positive dimensions required")
        self.width, self.replicas, self.chunk, self.passes = width, replicas, chunk, passes
        self.total = np.zeros(width, np.float64)
        self.weight = np.zeros((width, replicas, 4), np.float32)
        self.n = self.updates = 0
        self.buffer = []
        self.pending = None

    def choose(self, vector, draws):
        """Pass two independent uniforms in [0,1) for the registered 10% exploration policy."""
        if self.pending is not None:
            raise RuntimeError("answer outstanding")
        x = _finite(vector, (self.width,)).astype(np.float64, copy=True)
        u, v = _finite(draws, (2,))
        if not (0 <= u < 1 and 0 <= v < 1):
            raise ValueError("draws must lie in [0,1)")
        center = x - self.total / max(self.n, 1)
        length = float(np.linalg.norm(center))
        if not np.isfinite(length):
            raise ValueError("norm overflow")
        feature = (center / max(length, 1.0e-12)).astype(np.float32)
        scores = (feature @ self.weight.reshape(self.width, -1)).reshape(self.replicas, 4)
        chosen = np.full(self.replicas, int(4 * v)) if u < 0.1 else scores.argmax(1)
        self.pending = (x, feature, chosen)
        return chosen.copy()

    def observe(self, bits):
        if self.pending is None:
            raise RuntimeError("no outstanding action")
        b = np.asarray(bits)
        if b.shape != (self.replicas,) or b.dtype.kind not in "bui" or not np.isin(b, [0, 1]).all():
            raise ValueError("one 0/1 outcome per replica required")
        x, h, a = self.pending
        row = (h, a, b.astype(bool, copy=True))
        _update(self.weight, *row)
        self.total += x
        self.n += 1
        self.updates += 1
        self.pending = None
        if self.passes > 1:
            self.buffer.append(row)
        if len(self.buffer) == self.chunk:
            self.flush()

    def flush(self):
        if self.pending is not None:
            raise RuntimeError("answer outstanding")
        for _ in range(self.passes - 1):
            for event in self.buffer:
                _update(self.weight, *event)
                self.updates += 1
        self.buffer.clear()

    def export(self, path, replica=None):
        """Inference only. Never includes receipt labels, buffered vectors, or exploration history."""
        if self.pending is not None:
            raise RuntimeError("answer outstanding")
        if replica is not None and (type(replica) is not int or not 0 <= replica < self.replicas):
            raise ValueError("replica")
        w = self.weight if replica is None else self.weight[:, replica : replica + 1].copy()
        _atomic(path, weight=w, center=self.total / max(self.n, 1))
