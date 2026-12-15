"""Streaming pairwise-ridge preference memory: fixed-size FP64 statistics, no retained examples.

For every strict pair j > i in a verified event (reward[j] != reward[i]) the memory adds d = x[j] - x[i],
y = sign(reward[j] - reward[i]) to A = sum d d^T, b = sum d y, count = #pairs. The serving vector is
w = solve(A + s I, b) with s = trace(A) / count, the same ridge as `lab.farm_voice.readout.linear`
(`s**2 = mean(|d|^2)` there). Memory size is dim*dim + dim + O(1) floats however many events were seen.

Per event the update uses the n x n pair-graph Laplacian L = B^T B (B is the pair-incidence matrix), so that
sum d d^T = X^T L X and sum d y = X^T (B^T y). Only n x dim temporaries are built, never an m x dim pair matrix.
Rows are centred before the product; L has zero row sums, so this changes nothing mathematically and only
removes roundoff from large common offsets. No data-dependent scaling is applied.

Reads depend on the stored weights only: no task ids, seeds or grade feedback. The caller owns receipt
uniqueness, rollback and consent. Files are NPZ (no pickle), written atomically, and fail closed on load.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
from pathlib import Path

import numpy as np

VERSION = 1
_MEMORY_KEYS = {"kind", "version", "encoder", "dim", "count", "A", "b"}
_READER_KEYS = {"kind", "version", "encoder", "dim", "count", "w"}


def _encoder_id(encoder) -> str:
    if not isinstance(encoder, str) or not encoder.strip() or encoder != encoder.strip():
        raise ValueError("encoder must be a non-empty model+render fingerprint string")
    return encoder


def _dim(dim) -> int:
    if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)) or dim < 1:
        raise ValueError("dim must be a positive int")
    return int(dim)


def _matrix(x, dim: int, name: str) -> np.ndarray:
    if x is None:
        raise ValueError(f"{name} missing")
    try:
        out = np.array(x, dtype=np.float64)  # copy: callers may mutate theirs
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name} is not numeric") from e
    if out.ndim != 2 or out.shape[1] != dim:
        raise ValueError(f"{name} must have shape [n, {dim}], got {out.shape}")
    if not np.isfinite(out).all():
        raise ValueError(f"{name} has nonfinite values")
    return out


def _vector(v, name: str) -> np.ndarray:
    if v is None:
        raise ValueError(f"{name} missing")
    try:
        out = np.array(v, dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name} is not numeric") from e
    if out.ndim != 1 or not np.isfinite(out).all():
        raise ValueError(f"{name} must be a finite 1-D vector")
    return out


def _frozen(a: np.ndarray) -> np.ndarray:
    a = np.array(a, dtype=np.float64)
    a.setflags(write=False)
    return a


def _atomic_npz(path, **arrays) -> None:
    path = Path(path)
    if not path.parent.is_dir():
        raise FileNotFoundError(f"directory missing: {path.parent}")
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:  # a file object stops numpy from appending ".npz"
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _read_npz(path, keys: set, kind: str, encoder: str) -> dict:
    """Read only the expected keys; every failure is a ValueError and nothing is partially returned."""
    encoder = _encoder_id(encoder)
    try:
        with open(path, "rb") as fh, np.load(fh, allow_pickle=False) as f:  # own handle: no leak on a bad zip
            if set(f.files) != keys:
                raise ValueError(f"unexpected payload keys in {path}")
            small = {k: f[k] for k in ("kind", "version", "encoder", "dim", "count")}
            for k, dt in (("kind", "U"), ("version", "i"), ("encoder", "U"), ("dim", "i"), ("count", "i")):
                if small[k].shape != () or small[k].dtype.kind != dt:
                    raise ValueError(f"malformed field {k}")
            if str(small["kind"]) != kind or int(small["version"]) != VERSION:
                raise ValueError(f"not a version-{VERSION} {kind} file")
            if str(small["encoder"]) != encoder:
                raise ValueError("encoder mismatch")
            dim, count = int(small["dim"]), int(small["count"])
            if dim < 1 or count < 0:
                raise ValueError("bad dim or count")
            arrays = {k: f[k] for k in keys - set(small)}
    except ValueError:
        raise
    except Exception as e:  # BadZipFile, OSError, EOFError, KeyError, ...
        raise ValueError(f"unreadable file {path}: {type(e).__name__}") from e
    for a in arrays.values():
        if a.dtype != np.float64 or not np.isfinite(a).all():
            raise ValueError("array is not finite float64")
    return {"dim": dim, "count": count, **arrays}


class Reader:
    """Immutable serving weights plus provenance (encoder, dim, count). Holds no statistics or examples."""

    def __init__(self, w, encoder: str, count: int):
        w = np.asarray(w, dtype=np.float64)
        if w.ndim != 1 or w.size < 1 or not np.isfinite(w).all():
            raise ValueError("w must be a finite 1-D vector")
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 0:
            raise ValueError("count must be a non-negative int")
        self._w = _frozen(w)
        self.encoder = _encoder_id(encoder)
        self.count = int(count)

    @property
    def w(self) -> np.ndarray:
        return self._w  # read-only; the same buffer is never shared with a Memory

    @property
    def dim(self) -> int:
        return self._w.size

    def score(self, x) -> np.ndarray:
        x = _matrix(x, self.dim, "x")
        with np.errstate(over="ignore", invalid="ignore"):
            s = x @ self._w
        if not np.isfinite(s).all():
            raise ValueError("score overflow")
        return s

    def save(self, path) -> None:
        _atomic_npz(
            path,
            kind=np.array("reader"),
            version=np.array(VERSION, dtype=np.int64),
            encoder=np.array(self.encoder),
            dim=np.array(self.dim, dtype=np.int64),
            count=np.array(self.count, dtype=np.int64),
            w=self._w,
        )

    @classmethod
    def load(cls, path, encoder: str) -> Reader:
        d = _read_npz(path, _READER_KEYS, "reader", encoder)
        if d["w"].shape != (d["dim"],):
            raise ValueError("w shape does not match dim")
        return cls(d["w"], encoder, d["count"])


class Memory:
    """Sufficient statistics A (dim x dim), b (dim), count for pairwise ridge. Never stores examples."""

    KIND = "memory"
    GAP = False

    def __init__(self, dim: int, encoder: str):
        self.dim = _dim(dim)
        self.encoder = _encoder_id(encoder)
        self._A = np.zeros((self.dim, self.dim))
        self._b = np.zeros(self.dim)
        self._count = 0

    @property
    def count(self) -> int:
        return self._count

    @property
    def A(self) -> np.ndarray:
        v = self._A.view()
        v.setflags(write=False)
        return v

    @property
    def b(self) -> np.ndarray:
        v = self._b.view()
        v.setflags(write=False)
        return v

    def observe(self, x, rewards, *, verified: bool) -> int:
        """Add one event. Returns the number of strict pairs added.

        Returns 0 and changes nothing if `verified` is False or the event has no strict pair (all rewards equal).
        Raises ValueError (TypeError for a non-bool `verified`), also without changing anything, for a
        missing/malformed/nonfinite input.
        """
        if not isinstance(verified, (bool, np.bool_)):
            raise TypeError("verified must be a bool")
        x = _matrix(x, self.dim, "x")
        r = _vector(rewards, "rewards")
        if len(r) != len(x):
            raise ValueError(f"rewards length {len(r)} != rows {len(x)}")
        if not verified:
            return 0
        diff = r[None, :] - r[:, None]  # diff[i, j] = r[j] - r[i]
        sign = np.triu(np.sign(diff), 1)  # strict pairs j > i only
        m = int(np.count_nonzero(sign))
        if m == 0:
            return 0
        pair = np.abs(sign)
        # L = B^T B: degree on the diagonal, -1 per pair off-diagonal. c = B^T y.
        lap = -(pair + pair.T)
        lap[np.diag_indices_from(lap)] = pair.sum(0) + pair.sum(1)
        c = sign.sum(0) - sign.sum(1)  # c_j += y for the later row, c_i -= y for the earlier row
        xc = x - x.mean(0)
        with np.errstate(over="ignore", invalid="ignore"):  # overflow is caught by the finite check below
            gram = xc.T @ (lap @ xc)
        gram = (gram + gram.T) / 2  # exactly symmetric
        new_a = self._A + gram
        with np.errstate(over="ignore", invalid="ignore"):
            new_b = self._b + xc.T @ c  # sum_pairs (x_j - x_i) y; c sums to zero so the centring is exact
        if not (np.isfinite(new_a).all() and np.isfinite(new_b).all()):
            raise ValueError("statistics overflow")
        self._A, self._b, self._count = new_a, new_b, self._count + m
        return m

    def observe_batch(self, events, *, verified: bool) -> int:
        """Atomically update from verified (features, rewards) events in bounded blocks.

        No pairs cross event boundaries. See ../spikes/batched-preferences/NOTES.md.
        """
        if not isinstance(verified, (bool, np.bool_)):
            raise TypeError("verified must be a bool")
        if not verified:
            return 0
        a, b = self._A.copy(), self._b.copy()
        block = np.empty((256, self.dim), dtype=np.float64)
        target = np.ones(len(block), dtype=np.float64)
        used = count = 0

        def flush(n):
            d = block[:n]
            a[:] += d.T @ d
            b[:] += d.T @ target[:n] if self.GAP else d.sum(axis=0)

        with np.errstate(over="raise", invalid="raise"):
            try:
                for x, rewards in events:
                    x = _matrix(x, self.dim, "x")
                    r = _vector(rewards, "rewards")
                    if len(x) != len(r) or len(x) < 2:
                        raise ValueError("need at least two matched alternatives")
                    if self.GAP and len(r) != 2:
                        raise ValueError("one verified pair required")
                    for j in range(1, len(r)):
                        for i in range(j):
                            if r[i] == r[j] and not self.GAP:
                                continue
                            win, lose = (j, i) if r[j] > r[i] else (i, j)
                            if self.GAP:
                                target[used] = (r[win] - r[lose]) / 1000
                            np.subtract(x[win], x[lose], out=block[used])
                            used += 1
                            count += 1
                            if used == len(block):
                                flush(used)
                                used = 0
                if used:
                    flush(used)
                if not count:
                    return 0
                if not np.array_equal(a, a.T):
                    a = (a + a.T) * 0.5
            except FloatingPointError as exc:
                raise ValueError("statistics overflow") from exc
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError("statistics overflow")
        self._A, self._b, self._count = a, b, self._count + count
        return count

    def weights(self) -> np.ndarray:
        """w = solve(A + s I, b), s = trace(A)/count. Zeros when empty or when A has no energy."""
        if self._count == 0:
            return np.zeros(self.dim)
        s = float(np.trace(self._A)) / self._count
        if not s > 0:
            return np.zeros(self.dim)
        w = np.linalg.solve(self._A + s * np.eye(self.dim), self._b)
        if not np.isfinite(w).all():
            raise ValueError("serving weights nonfinite")
        return w

    def reader(self) -> Reader:
        """Detached snapshot: later observe() calls never change it."""
        return Reader(self.weights(), self.encoder, self._count)

    def save(self, path) -> None:
        _atomic_npz(
            path,
            kind=np.array(self.KIND),
            version=np.array(VERSION, dtype=np.int64),
            encoder=np.array(self.encoder),
            dim=np.array(self.dim, dtype=np.int64),
            count=np.array(self._count, dtype=np.int64),
            A=self._A,
            b=self._b,
        )

    @classmethod
    def load(cls, path, encoder: str) -> Memory:
        d = _read_npz(path, _MEMORY_KEYS, cls.KIND, encoder)
        dim, count, a, b = d["dim"], d["count"], d["A"], d["b"]
        if a.shape != (dim, dim) or b.shape != (dim,):
            raise ValueError("A or b shape does not match dim")
        if not np.array_equal(a, a.T) or (np.diag(a) < 0).any():
            raise ValueError("A is not a symmetric PSD-diagonal matrix")
        if count == 0 and (a.any() or b.any()):
            raise ValueError("nonzero statistics with zero count")
        m = cls(dim, encoder)
        m._A, m._b, m._count = a.copy(), b.copy(), count
        return m


class GapMemory(Memory):
    """One verified pair per event. A tie is a zero target, not missing feedback."""

    KIND = "pair-gap-1000"
    GAP = True

    def observe(self, x, rewards, *, verified: bool) -> int:
        return self.observe_batch([(x, rewards)], verified=verified)
