"""Per-pair grading, counts and the whole-stream paired bootstrap.

Experiment: [World-paired decision learning](../experiments/planned/2026-12-16-world-paired-learning.md).

Pseudocode:
    winner(world) = option with strictly higher official profit, or None on a tie
    verified pair = both the low and the high world have a winner; reversal if the two winners differ, else stable
    per stream and arm count:
        reversals, both-correct reversals, stable pairs, false reversals (reader flips on a stable pair),
        small-change worlds (hi vs hi+25%) stable pairs and false flips, per-world correct decisions, regret
    contrast(arm_a, arm_b) = sum_stream both-correct_a / sum_stream reversals - the same for arm_b
    interval = percentile 2.5, 97.5 over 10 000 resamples of whole streams, default_rng(0), draws with zero reversals
               omitted and counted
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

COUNTS = (
    "pairs",
    "verified",
    "reversals",
    "both_correct_reversals",
    "stable",
    "false_reversals",
    "stable_both_correct",
    "small_stable",
    "small_false_flips",
    "small_reversals",
    "small_reversal_flips",
    "world_decisions",
    "world_correct",
    "regret_sum",
    "regret_worlds",
)
IDX = {"lo": 0, "hi": 1, "hip": 2}


def win(profits: Sequence[int]) -> int | None:
    return None if profits[0] == profits[1] else (0 if profits[0] > profits[1] else 1)


def pair_counts(profits: Mapping[str, Sequence[int]], bits: str) -> dict[str, float]:
    """Counts one arm earns on one pair. ``bits`` has one 0/1 per world in order lo, hi, hip."""
    b = [int(c) for c in bits]
    w = {k: win(profits[k]) for k in IDX}
    c = dict.fromkeys(COUNTS, 0)
    c["pairs"] = 1
    for k, i in IDX.items():
        if w[k] is not None:
            c["world_decisions"] += 1
            c["world_correct"] += int(b[i] == w[k])
        best = max(profits[k])
        c["regret_sum"] += (best - profits[k][b[i]]) / best
        c["regret_worlds"] += 1
    if w["lo"] is not None and w["hi"] is not None:
        c["verified"] = 1
        if w["lo"] != w["hi"]:
            c["reversals"] = 1
            c["both_correct_reversals"] = int(b[0] == w["lo"] and b[1] == w["hi"])
        else:
            c["stable"] = 1
            c["false_reversals"] = int(b[0] != b[1])
            c["stable_both_correct"] = int(b[0] == w["lo"] and b[1] == w["hi"])
    if w["hi"] is not None and w["hip"] is not None:
        if w["hi"] == w["hip"]:
            c["small_stable"] = 1
            c["small_false_flips"] = int(b[1] != b[2])
        else:
            c["small_reversals"] = 1
            c["small_reversal_flips"] = int(b[1] != b[2])
    return c


def per_stream(
    rows: Sequence[Mapping[str, Any]], arms: Sequence[str], n_streams: int
) -> dict[str, dict[str, np.ndarray]]:
    """``out[stratum][arm]`` is an ``(n_streams, len(COUNTS))`` array; stratum ``all`` pools the three."""
    strata = ("synthetic", "official", "large")
    out = {s: {a: np.zeros((n_streams, len(COUNTS))) for a in arms} for s in (*strata, "all")}
    for r in rows:
        for a in arms:
            v = np.array([pair_counts(r["profits"], r["preds"][a])[k] for k in COUNTS], dtype=np.float64)
            out[r["stratum"]][a][r["stream"]] += v
            out["all"][a][r["stream"]] += v
    return out


def ratio(arr: np.ndarray, num: str, den: str) -> float:
    d = arr[:, COUNTS.index(den)].sum()
    return float(arr[:, COUNTS.index(num)].sum() / d) if d else float("nan")


def bootstrap_diff(
    a: np.ndarray, b: np.ndarray, num: str, den: str, draws: int = 10_000, seed: int = 0
) -> dict[str, Any]:
    """Pooled-ratio difference a - b over whole streams with a percentile interval. Streams are the unit."""
    ni, di = COUNTS.index(num), COUNTS.index(den)
    n = len(a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))
    da = a[:, di][idx].sum(axis=1)
    db = b[:, di][idx].sum(axis=1)
    ok = (da > 0) & (db > 0)
    # both arms share the denominator when the pair sets are identical (they are in this study)
    ra = a[:, ni][idx].sum(axis=1)[ok] / da[ok]
    rb = b[:, ni][idx].sum(axis=1)[ok] / db[ok]
    diff = ra - rb
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {
        "difference": ratio(a, num, den) - ratio(b, num, den),
        "interval": [float(lo), float(hi)],
        "draws_used": int(ok.sum()),
        "draws_omitted": int((~ok).sum()),
        "streams": n,
        "a": ratio(a, num, den),
        "b": ratio(b, num, den),
    }


def pairwise_tally(rows: Sequence[Mapping[str, Any]], a: str, b: str) -> dict[str, int]:
    """On verified reversals: pairs where only a, only b, both or neither got both decisions right."""
    t = {"only_a": 0, "only_b": 0, "both": 0, "neither": 0}
    for r in rows:
        ca, cb = (pair_counts(r["profits"], r["preds"][x]) for x in (a, b))
        if not ca["reversals"]:
            continue
        x, y = ca["both_correct_reversals"], cb["both_correct_reversals"]
        t["both" if x and y else "only_a" if x else "only_b" if y else "neither"] += 1
    return t


def swap_report(rows: Sequence[Mapping[str, Any]], arm: str) -> dict[str, int]:
    """On verified reversals: does ranking with the partner world's cash give the partner world's winner?"""
    out = {"reversals": 0, "swap_follows_partner": 0, "own_context_follows_partner": 0, "decisions_changed_by_swap": 0}
    for r in rows:
        w = {k: win(r["profits"][k]) for k in ("lo", "hi")}
        if w["lo"] is None or w["hi"] is None or w["lo"] == w["hi"]:
            continue
        own = [int(c) for c in r["preds"][arm][:2]]
        sw = [int(c) for c in r["preds"]["swap_" + arm][:2]]
        out["reversals"] += 1
        out["swap_follows_partner"] += int(sw[0] == w["hi"] and sw[1] == w["lo"])
        out["own_context_follows_partner"] += int(own[0] == w["hi"] and own[1] == w["lo"])
        out["decisions_changed_by_swap"] += int(sw[0] != own[0]) + int(sw[1] != own[1])
    return out
