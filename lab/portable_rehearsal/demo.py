"""One-bit acquisition demo. NumPy only; 'python -m lab.portable_rehearsal.demo --help'."""

from __future__ import annotations

import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from .learner import Writer
from .serve import states

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
POLICIES = ("once", "1", "64", "256", "616")
STRATA = ("balanced", "balanced noisy", "skewed", "skewed noisy")


def check(data):
    meta = json.loads((data / "manifest.json").read_text())
    expected = {kind + ext for kind in ["practice", "audit"] for ext in (".npz", ".json")} | {"acting.json"}
    if set(meta["files"]) != expected or any(
        hashlib.sha256((data / k).read_bytes()).hexdigest() != v for k, v in meta["files"].items()
    ):
        raise ValueError("unexpected or corrupt data")


def labels(role, block):
    # Verifier only. The writer never receives indices, topics, or the unchosen action outcomes.
    records = json.loads((DATA / (role + ".json")).read_text())
    ids = np.array([r["intent"] for r in records])
    perm = np.random.default_rng([20261722, block]).permutation(77)
    rows = []
    if not np.all(np.bincount(ids, minlength=77) == 8):
        raise ValueError("missing inputs")
    for counts in ([20, 19, 19, 19], [50, 9, 9, 9]):
        actions = np.repeat(np.arange(4), counts)[perm][ids]
        targets = (actions + np.arange(4)[:, None]) % 4
        rows.extend([targets, targets])
    return np.vstack(rows)


def practice(x, block, policy):
    m = Writer(replicas=16, chunk=1 if policy == "once" else int(policy), passes=1 if policy == "once" else 8)
    truth = labels("practice", block)
    order = np.random.default_rng([20261723, block]).permutation(len(x))
    rng = np.random.default_rng([20261724, block])
    hits = np.zeros(16, int)
    noise = np.tile(np.repeat([0.0, 0.1], 4), 2)
    for i in order:
        u = rng.random(3)
        choices = m.choose(x[i], u[:2])
        correct = choices == truth[:, i]
        hits += correct
        m.observe(correct ^ (u[2] < noise))
    m.flush()
    if m.n != 616 or m.updates != 616 * m.passes or m.buffer:
        raise RuntimeError("charge count or flush mismatch")
    return m, hits.reshape(4, 4).sum(1)


def serve(model):
    with tempfile.TemporaryDirectory(prefix="pppc-read-") as folder:
        d = Path(folder)
        model.export(d / "w.npz")
        shutil.copy(HERE / "serve.py", d)
        shutil.copy(DATA / "audit.npz", d / "x.npz")
        subprocess.run([sys.executable, "-I", "serve.py", "w.npz", "x.npz", "choices.npy"], cwd=d, check=True)
        return np.load(d / "choices.npy", allow_pickle=False)


def run(block, policies, x):
    scored = {}
    for k in policies:
        model, live = practice(x, block, k)
        scored[k] = (live, serve(model))
    truth = labels("audit", block)
    old = scored["once"][1] == truth
    rare = truth != np.tile(np.arange(4), 4)[:, None]
    out = {}
    for k, (live, pred) in scored.items():
        hit = pred == truth
        out[k] = np.stack([t.reshape(4, -1).sum(1) for t in [hit, hit & ~old, ~hit & old, hit & rare]] + [live], axis=1)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="all 32 blocks, all five schedules, slower")
    parser.add_argument("--block", type=int, choices=range(32), help="one mapping block (default 0)")
    parser.add_argument("--all-sizes", action="store_true", help="add immediate, 64 and 616")
    args = parser.parse_args()
    if args.block is not None and args.full:
        parser.error("choose one block or --full")
    check(DATA)
    x = states(DATA / "practice.npz")
    blocks = range(32) if args.full else [args.block or 0]
    policies = POLICIES if args.full or args.all_sizes else ("once", "256")
    start = time.monotonic()
    actual = []
    for i in blocks:
        actual.append(run(i, policies, x))
        print(f"block {i} complete ({time.monotonic() - start:.1f} s)", flush=True)
    ref = json.loads((DATA / "acting.json").read_text())
    ok = True
    print("Each cell: practice hits | held-out hits | gains/losses vs once. Denominator:", len(blocks) * 4 * 616)
    for k in policies:
        seq = np.stack([r[k] for r in actual])
        ok &= np.array_equal(seq, np.asarray(ref[k])[list(blocks)])
        for name, (total, won, lost, rare, live) in zip(STRATA, seq.sum(0), strict=True):
            print(f"{k:>4} {name:16}  {live:>6} | {total:>6} | +{won} / -{lost}")
    if not ok:
        raise RuntimeError("Replay differs from archived counts. Check NumPy and BLAS versions; do not report parity.")
    print("Verified against archived per-block counts. Same public cohort, not a new trial.")


if __name__ == "__main__":
    main()
