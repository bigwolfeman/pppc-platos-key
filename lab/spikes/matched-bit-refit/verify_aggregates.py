"""Stdlib + NumPy audit of the archived own-policy counts (acting.json) against chunks.json.

Recomputes pointwise gains and a paired block bootstrap. Block-conditional sensitivity over the same 32 mapping
blocks, not new evidence. Reads only the two tracked JSON files; no torch, no raw archives.
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
STRATA = ("balanced", "balanced noisy", "skewed", "skewed noisy")
FIELDS = ("correct", "wins_vs_once", "losses_vs_once", "rare_hits", "practice_hits")
N = 78_848  # decisions per stratum: 32 blocks x 2,464; matches the published practice denominator
DRAWS = 10_000


def load():
    read = lambda f: {k: np.array(v, dtype=np.int64) for k, v in json.loads((HERE / f).read_text()).items()}
    return read("acting.json"), read("chunks.json")


def gain(a, num, den, field):
    """Per-block, per-stratum difference of one count field: shape (32, 4)."""
    return a[num][:, :, field] - a[den][:, :, field]


def bootstrap(per_block, draws=DRAWS, seed=0):
    """Paired block bootstrap of total gain / N in percentage points; per_block is (32, 4). Returns (4, 3)."""
    idx = np.random.default_rng(seed).integers(0, per_block.shape[0], (draws, per_block.shape[0]))
    boot = per_block[idx].sum(1) / N * 100  # (draws, 4)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return np.stack([per_block.sum(0) / N * 100, lo, hi], axis=1)


def comparisons(a):
    out = {}
    for name, size in (("chunk256", "256"), ("full", "616"), ("immediate", "1")):
        out[f"{name} vs once, practice"] = gain(a, size, "once", 4)
        out[f"{name} vs once, held"] = gain(a, size, "once", 0)
    out["chunk256 vs immediate, held"] = gain(a, "256", "1", 0)
    return out


def consistency(a, c):
    """Returns a list of discrepancy strings; empty if the archives agree."""
    bad = []
    for k, v in a.items():
        if v.shape != (32, 4, 5):
            bad.append(f"shape {k} {v.shape}")
        net = v[:, :, 1] - v[:, :, 2]
        if not np.array_equal(net, v[:, :, 0] - a["once"][:, :, 0]):
            bad.append(f"wins-losses != correct-once block-wise at {k}")
    if a["once"][:, :, 1:3].any():
        bad.append("once has nonzero wins/losses")
    if not np.array_equal(a["616"][:, :, 4], a["once"][:, :, 4]):
        bad.append("full-buffer practice differs from once")
    for k in ("once", "616"):
        if not np.array_equal(a[k][:, :, [0, 3]], c[k][:, :, [0, 3]]):
            bad.append(f"acting vs chunks held/rare differ at {k}")
    return bad


if __name__ == "__main__":
    a, c = load()
    print("discrepancies:", consistency(a, c) or "none")
    for name, g in comparisons(a).items():
        print(name)
        for s, (m, lo, hi) in zip(STRATA, bootstrap(g)):
            print(f"  {s:15s} net {int(g[:, STRATA.index(s)].sum()):+6d}  {m:+6.2f} pp [{lo:+.2f}, {hi:+.2f}]")
