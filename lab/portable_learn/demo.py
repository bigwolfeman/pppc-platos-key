"""Learn a branch from measured alternatives, then independently forecast from a new process."""

import argparse
import hashlib
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from lab.portable_route.workload import EXPECTED_SQLITE, measure

from .reader import read, states

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def check(data):
    manifest = json.loads((data / "manifest.json").read_text())
    files = {"practice.npz", "audit.npz", "receipts.npz", "prior.npz", "truth.npz"}
    if set(manifest["files"]) != files or any(
        hashlib.sha256((data / name).read_bytes()).hexdigest() != manifest["files"][name] for name in files
    ):
        raise ValueError("changed demo inputs")


def fit(x, cost, w):
    if cost.shape != (len(x), 2) or not np.isfinite(cost).all() or not (cost > 0).all():
        raise ValueError("two measured costs required")
    read(w, x)
    v = x @ w[1:, :-1].T + w[1:, -1]
    measured = np.take_along_axis(cost, (v > 0).astype(int), axis=1)
    label = np.sign(measured[:, 0].astype("d") - measured[:, 1])
    use = label != 0
    features = x[use]
    y = label[use]
    out = w.copy()
    if len(y):
        mean = features.mean(0)
        a = features - mean
        g = a @ a.T
        reg = 0.01 * np.trace(g) / len(g)
        coef = a.T @ np.linalg.solve(g + reg * np.eye(len(g)), y - y.mean()) if reg else np.zeros_like(mean)
        out[0] = np.r_[coef, y.mean() - mean @ coef]
    return out, int(sum(use))


def costs(path, recorded):
    with np.load(path, allow_pickle=False) as f:
        jobs = f["jobs"]
        observed = f["ticks"]
    if recorded:
        return observed, True
    local = np.array([measure(*map(int, j)) for j in jobs])
    same = np.array_equal(local, observed)
    if not same and sqlite3.sqlite_version == EXPECTED_SQLITE:
        raise ValueError("unexpected tick mismatch on pinned version; check SQLite build")
    return local, same


def forecast(weights, query):
    with tempfile.TemporaryDirectory(prefix="pppc-cpu-read-") as folder:
        p = Path(folder)
        np.save(p / "w.npy", weights, allow_pickle=False)
        shutil.copy(query, p / "x.npz")
        shutil.copy(HERE / "reader.py", p)
        subprocess.run([sys.executable, "-I", "reader.py", "w.npy", "x.npz", "out.npy"], cwd=p, check=True)
        return np.load(p / "out.npy", allow_pickle=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recorded", action="store_true", help="Use saved tick counts, no local SQL measurement.")
    a = parser.parse_args()
    check(DATA)
    with np.load(DATA / "prior.npz", allow_pickle=False) as f:
        w = np.vstack([f["gate"], f["values"]])
    print(
        "Stream 0, original BF16 public task states; "
        + ("recorded counts" if a.recorded else "local SQLite " + sqlite3.sqlite_version)
    )
    c, train_ok = costs(DATA / "receipts.npz", a.recorded)
    new, k = fit(states(DATA / "practice.npz"), c, w)
    np.testing.assert_array_equal(w[1:], new[1:])
    print(
        f"Practice: {k}/{len(c)} actual differences between plans selected by the two branches. Value weights unchanged."
    )
    old = forecast(w, DATA / "audit.npz")
    post = forecast(new, DATA / "audit.npz")
    ticks, test_ok = costs(DATA / "truth.npz", a.recorded)
    if train_ok and test_ok:
        with np.load(DATA / "truth.npz", allow_pickle=False) as truth:
            for name, actual in [("before", old), ("after", post), ("gate", new[0])]:
                np.testing.assert_allclose(actual, truth[name], atol=1.0e-7, rtol=0)
            for name, actual in [("before", old), ("after", post)]:
                np.testing.assert_array_equal(actual > 0, truth[name] > 0)
        print("Sealed reference reproduced (new process per policy).")
    else:
        print("Local costs differ from the archive. Local results only, no reference parity claimed.")
    a, b = [ticks[np.arange(len(ticks)), (s > 0).astype(int)] for s in [old, post]]
    best = ticks.min(1)
    print(
        f"Test: optimal {sum(a == best)}/{len(a)} -> {sum(b == best)}/{len(b)}; improved {sum(b < a)}, worsened {sum(b > a)}, tied {sum(a == b)}."
    )
    print(
        f"Both practice plans: {c.sum():,} ticks. Held-out change (old minus new): {a.sum() - b.sum():,} ticks. One illustrative stream, NOT a net savings estimate."
    )


if __name__ == "__main__":
    main()
