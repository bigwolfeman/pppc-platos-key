"""Streaming ridge writer and a tiny JSON reader. No raw history is stored.

pseudocode
    y(receipt)   = ln(cost_scan / cost_index)               # > 0 means the index plan is cheaper
    x(job)       = expand(job)                              # shared block + one block per family, 48 numbers
    writer state = A = sum x x^T, b = sum x y, count, per-family (n, sum of squared prequential residuals)
    w            = solve(A + L, b + L w0)                   # L = diagonal ridge, w0 = weights that equal the frozen heuristic
    reader       = w and per-family residual sigma           # decision = index iff x.w > 0, stdlib arithmetic only
    with zero data w == w0, so the reader reproduces the frozen heuristic exactly

Files are JSON (no pickle), content-addressed, written atomically and checked on load.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

from .features import DIM, ENCODER, expand, frozen, full_dim, phi, prior_weights
from .worlds import FAMILIES

LAMBDA_SHARED = 0.5
LAMBDA_FAMILY = 0.5
SIGMA_PRIOR = 0.7
SIGMA_PRIOR_N = 2.0
Y_CLIP = 6.0


class LearnError(ValueError):
    pass


def target(c_scan: float, c_index: float) -> float:
    if not (math.isfinite(c_scan) and math.isfinite(c_index) and c_scan > 0 and c_index > 0):
        raise LearnError("costs must be positive finite numbers")
    return max(-Y_CLIP, min(Y_CLIP, math.log(c_scan / c_index)))


def _ridge():
    lam = np.full(full_dim(), LAMBDA_FAMILY)
    lam[:DIM] = LAMBDA_SHARED
    return lam


def atomic_json(path: Path, obj) -> str:
    """Write canonical JSON atomically; returns the sha256 of the bytes."""
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return hashlib.sha256(data).hexdigest()


class Writer:
    def __init__(self):
        d = full_dim()
        self.A = np.zeros((d, d))
        self.b = np.zeros(d)
        self.count = 0
        self.fam_n = {f: 0 for f in FAMILIES}
        self.fam_sse = {f: 0.0 for f in FAMILIES}

    def weights(self) -> np.ndarray:
        lam, w0 = _ridge(), np.array(prior_weights())
        return np.linalg.solve(self.A + np.diag(lam), self.b + lam * w0)

    def observe(self, job, y: float) -> None:
        x = np.array(expand(job))
        if not np.isfinite(y):
            raise LearnError("target must be finite")
        resid = y - float(x @ self.weights())  # prequential: the residual before this example is learned
        self.fam_n[job["family"]] += 1
        self.fam_sse[job["family"]] += resid * resid
        self.A += np.outer(x, x)
        self.b += x * y
        self.count += 1

    def reader(self) -> dict:
        sig = {
            f: math.sqrt((self.fam_sse[f] + SIGMA_PRIOR_N * SIGMA_PRIOR**2) / (self.fam_n[f] + SIGMA_PRIOR_N))
            for f in FAMILIES
        }
        return {
            "kind": "sqlwatch-reader",
            "encoder": ENCODER,
            "count": self.count,
            "w": self.weights().tolist(),
            "sigma": sig,
        }

    def to_json(self) -> dict:
        return {
            "kind": "sqlwatch-writer",
            "encoder": ENCODER,
            "count": self.count,
            "A": self.A.tolist(),
            "b": self.b.tolist(),
            "fam_n": self.fam_n,
            "fam_sse": self.fam_sse,
        }

    @classmethod
    def from_json(cls, obj) -> Writer:
        if not isinstance(obj, dict) or obj.get("kind") != "sqlwatch-writer" or obj.get("encoder") != ENCODER:
            raise LearnError("not a writer for this encoder")
        w = cls()
        A, b = np.array(obj["A"], dtype=float), np.array(obj["b"], dtype=float)
        if A.shape != w.A.shape or b.shape != w.b.shape or not (np.isfinite(A).all() and np.isfinite(b).all()):
            raise LearnError("bad writer arrays")
        w.A, w.b, w.count = A, b, int(obj["count"])
        w.fam_n, w.fam_sse = dict(obj["fam_n"]), dict(obj["fam_sse"])
        if set(w.fam_n) != set(FAMILIES) or set(w.fam_sse) != set(FAMILIES):
            raise LearnError("bad family stats")
        return w


def check_reader(obj) -> dict:
    if (
        not isinstance(obj, dict)
        or obj.get("kind") != "sqlwatch-reader"
        or obj.get("encoder") != ENCODER
        or set(obj) != {"kind", "encoder", "count", "w", "sigma"}
    ):
        raise LearnError("not a reader for this encoder")
    if not isinstance(obj["w"], list) or len(obj["w"]) != full_dim():
        raise LearnError("bad weight length")
    if not all(type(v) in (int, float) and math.isfinite(v) for v in obj["w"]):
        raise LearnError("nonfinite weights")
    if set(obj["sigma"]) != set(FAMILIES) or not all(math.isfinite(s) and s > 0 for s in obj["sigma"].values()):
        raise LearnError("bad sigma")
    return obj


def margin(reader, job) -> float:
    """ln(cost_scan/cost_index) predicted from the weights; pure stdlib arithmetic. reader None = frozen prior."""
    base = phi(job)
    if reader is None:
        w = prior_weights()
        return sum(a * b for a, b in zip(base, w[:DIM]))
    w = reader["w"]
    k = DIM * (1 + FAMILIES.index(job["family"]))
    return sum(x * (w[i] + w[k + i]) for i, x in enumerate(base))


def decide(reader, job) -> int:
    return int(margin(reader, job) > 0)


def p_wrong(reader, job) -> float:
    """Chance the sign of the margin is wrong under the family residual sigma (normal approximation)."""
    sigma = SIGMA_PRIOR if reader is None else reader["sigma"][job["family"]]
    z = abs(margin(reader, job)) / sigma
    return 0.5 * math.erfc(z / math.sqrt(2))


def reader_digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def prior_matches_frozen(jobs) -> bool:
    return all(decide(None, j) == frozen(j) for j in jobs)
