"""Manual, local, one-bit research interface. Read WORKSPACE.md before use."""

from __future__ import annotations

import argparse
import hashlib
import os
import secrets
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .learner import Writer, _atomic
from .serve import predict, states

HERE = Path(__file__).resolve().parent
WIDTH = 4096
DELAYS = (1, 2, 4, 7)
SCHEMA = "pppc-one-bit/1:qwen35-9b:raw-prehead:1,2,4,7"


def checksum(values):
    h = hashlib.sha256()
    for key, v in sorted(values.items()):
        h.update(repr((key, v.shape, v.dtype.str)).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def save(path, m, tag):
    if m.replicas != 1 or m.width != WIDTH or bool(tag) != (m.pending is not None):
        raise ValueError("invalid pending state")
    queue = m.buffer
    v = {
        "schema": np.array(SCHEMA),
        "meta": np.array([m.chunk, m.passes, m.n, m.updates], dtype="i8"),
        "weight": m.weight,
        "sum": m.total,
        "features": np.array([r[0] for r in queue], dtype="f").reshape(-1, WIDTH),
        "actions": np.array([r[1][0] for r in queue], dtype="u1"),
        "bits": np.array([r[2][0] for r in queue], dtype="u1"),
        "event": np.array(tag),
    }
    if tag:
        v["pending"], v["pending_feature"], v["proposal"] = m.pending
    _atomic(path, **v, integrity=np.array(checksum(v)))


def load(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected a local writer file")
    with np.load(path, allow_pickle=False) as f:
        v = dict(f)
    if str(v.pop("integrity", "")) != checksum(v) or str(v["schema"]) != SCHEMA:
        raise ValueError("wrong contract or corrupted checkpoint")
    size, passes, n, updates = map(int, v["meta"])
    tag = str(v["event"])
    length = len(v["actions"])
    if not (
        1 <= size <= 616
        and passes in (1, 8)
        and 0 <= length < size
        and n >= length
        and updates == n + (n - length) * (passes - 1)
    ) or (passes == 1 and length):
        raise ValueError("invalid counters")

    def field(k, shape, dtype):
        t = v[k]
        if t.shape != shape or t.dtype != np.dtype(dtype) or not np.isfinite(t).all():
            raise ValueError(f"bad field: {k}")
        return t

    m = Writer(WIDTH, 1, size, passes)
    m.n = n
    m.updates = updates
    m.weight = field("weight", (WIDTH, 1, 4), "f")
    m.total = field("sum", (WIDTH,), "d")
    x = field("features", (length, WIDTH), "f")
    a = field("actions", (length,), "u1")
    b = field("bits", (length,), "u1")
    if (a > 3).any() or (b > 1).any():
        raise ValueError("invalid replay")
    m.buffer = [(x[i].copy(), a[i : i + 1].astype(int), b[i : i + 1].astype(bool)) for i in range(length)]
    if tag:
        r = field("proposal", (1,), "i8")
        raw = field("pending", (WIDTH,), "d")
        feature = field("pending_feature", (WIDTH,), "f")
        if not 0 <= r[0] < 4 or len(tag) != 24:
            raise ValueError("bad proposal")
        m.pending = raw, feature, r
    return m, tag


@contextmanager
def locked(folder):
    import fcntl

    if (
        folder.is_symlink()
        or not folder.is_dir()
        or folder.stat().st_mode & 0o077
        or folder.stat().st_uid != os.getuid()
    ):
        raise ValueError("use your own private workspace directory (0700)")
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield folder / "state.npz"
        os.fsync(fd)
    finally:
        os.close(fd)


def initialize(folder, chunk=256, passes=8):
    if type(chunk) is not int or chunk not in range(1, 617) or passes not in (1, 8):
        raise ValueError("schedule")
    folder.mkdir(mode=0o700, parents=False, exist_ok=False)
    with locked(folder) as p:
        save(p, Writer(WIDTH, 1, chunk, passes), "")


def propose(folder, vector, explore=False):
    with locked(folder) as p:
        model, _ = load(p)
        coin = np.random.default_rng().random(2) if explore else [0.99, 0.5]
        k = int(model.choose(vector, coin)[0])
        tag = secrets.token_hex(12)
        save(p, model, tag)
        return tag, k


def feedback(folder, event, answer):
    with locked(folder) as p:
        model, tag = load(p)
        if not tag or tag != event:
            raise ValueError("no matching pending event; check status")
        if answer == "skip":
            model.pending = None
        elif answer in ("yes", "no"):
            model.observe([answer == "yes"])
        else:
            raise ValueError("expected yes, no or skip")
        save(p, model, "")


def status(folder):
    with locked(folder) as p:
        model, tag = load(p)
        q = {
            "observed": model.n,
            "updates": model.updates,
            "buffered": len(model.buffer),
            "chunk": model.chunk,
            "passes": model.passes,
            "pending": tag or None,
        }
        if tag:
            q["proposal_weekdays"] = DELAYS[int(model.pending[2][0])]
        return q


def flush(folder):
    with locked(folder) as p:
        model, tag = load(p)
        model.flush()
        save(p, model, tag)


def export(folder):
    with locked(folder) as p:
        model, tag = load(p)
        if tag or model.buffer or model.n == 0:
            raise ValueError("need observations and no pending or buffered events; use feedback or flush first")
        out = folder / ("reader-" + secrets.token_hex(8) + ".npz")
        model.export(out)
        return out


def demo():
    with tempfile.TemporaryDirectory(prefix="pppc-workspace-") as tmp:
        folder = Path(tmp) / "study"
        initialize(folder, chunk=8)
        x = np.eye(4, WIDTH, dtype="f")
        rng = np.random.default_rng(13)
        correct = 0
        for j in range(35):
            target = int(rng.integers(4))
            event, k = propose(folder, x[target])
            correct += int(k == target)
            feedback(folder, event, "yes" if k == target else "no")
        print("Synthetic sanity check, not test accuracy. Correct during acquisition:", correct, "of 35")
        print("Before flush:", status(folder))
        flush(folder)
        print("After flush:", status(folder))
        reader = export(folder)
        v = predict(reader, x)
        print("Read-only predictions for the four synthetic inputs:", v[0].tolist())
        if not np.array_equal(v[0], np.arange(4)):
            raise RuntimeError("planted learning check")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo")
    for name in ("init", "propose", "feedback", "flush", "export", "status"):
        p = sub.add_parser(name)
        p.add_argument("folder", type=Path)
        if name == "init":
            p.add_argument("--chunk", type=int, default=256)
            p.add_argument("--passes", type=int, choices=[1, 8], default=8)
        if name == "propose":
            g = p.add_mutually_exclusive_group(required=True)
            g.add_argument("--row", type=int)
            g.add_argument("--vector", type=Path)
            p.add_argument("--explore", action="store_true")
        if name == "feedback":
            p.add_argument("event")
            p.add_argument("answer", choices=["yes", "no", "skip"])
    a = parser.parse_args()
    if a.cmd == "demo":
        return demo()
    if a.cmd == "init":
        initialize(a.folder, a.chunk, a.passes)
    if a.cmd == "propose":
        if a.row is not None:
            if not 0 <= a.row < 616:
                parser.error("row must be in 0..615")
            vector = states(HERE / "data/practice.npz")[a.row]
        else:
            vector = np.load(a.vector, allow_pickle=False)
        event, k = propose(a.folder, vector, a.explore)
        print("event", event, "index", k, "weekdays", DELAYS[k])
        return
    if a.cmd == "feedback":
        feedback(a.folder, a.event, a.answer)
    if a.cmd == "flush":
        flush(a.folder)
    if a.cmd == "export":
        print("reader", export(a.folder))
        return
    print(status(a.folder))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as e:
        sys.exit(str(e))
