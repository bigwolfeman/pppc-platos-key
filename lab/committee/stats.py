"""Offline statistics for the committee acquisition study: compare(rows) -> JSON-safe dict.

Pseudocode:
    validate rows (exact fields, unique ids, finite outcomes, picks in range, rate constant,
        every stream 0..23 has exactly 32 d3 and 64 d5 tasks)
    for each d in (3, 5) and checkpoint in (4, 8, 16, 32):
        choice[arm][task] = outcomes[picks[arm][index]]; oracle = best score, ties to the first action
        arm table: n, best_k (score equals the task maximum, ties count), successes, mean score, mean profit
        contrast A - B on the same tasks: task wins/losses/ties on score, actions changed,
            successes gained/lost, and per metric (score, profit, success) the equal-stream mean difference,
            per-stream differences, streams better/worse/tie, percentile 95% interval over whole-stream resamples
        interaction (descriptive): joint - task - rival + uniform, same intervals
    resample: streams sorted, default_rng(0).integers(0, 24, (10000, 24)); one matrix for every interval

Streams are the independent units; tasks inside a stream are averaged first, never pooled as replicates.
Only joint - uniform at d=5, checkpoint 32 is primary; the rest are exploratory and descriptive.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from numbers import Integral, Real

import numpy as np

ARMS = ("uniform", "rival", "task", "joint", "spread", "geometry", "rate")
CHECKPOINTS = (4, 8, 16, 32)
DEPTHS = (3, 5)
TASKS_PER_STREAM = {3: 32, 5: 64}
N_STREAMS = 24
DRAWS = 10000
SEED = 0
METRICS = ("score", "profit", "success")
ROW_FIELDS = frozenset({"id", "stream", "d", "outcomes", "picks"})
OUTCOME_FIELDS = frozenset({"score", "profit", "success", "status"})
CONTRASTS = (
    ("joint", "uniform"),
    ("task", "uniform"),
    ("rival", "uniform"),
    ("joint", "task"),
    ("joint", "rival"),
    ("spread", "uniform"),
    ("geometry", "uniform"),
    ("joint", "spread"),
    ("joint", "geometry"),
    ("uniform", "rate"),
    ("joint", "rate"),
)
PRIMARY = (5, 32, "joint", "uniform")


def _int(value: object, what: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{what} must be an int, got {value!r}")
    if not low <= int(value) <= high:
        raise ValueError(f"{what} must be in [{low}, {high}], got {value!r}")
    return int(value)


def _fields(obj: object, fields: frozenset, what: str) -> Mapping:
    if not isinstance(obj, Mapping):
        raise TypeError(f"{what} must be a dict")
    if set(obj) != fields:
        raise ValueError(f"{what} fields must be exactly {sorted(fields)}, got {sorted(map(str, obj))}")
    return obj


def _validate(rows: Sequence[Mapping], arm_names=ARMS) -> list[dict]:
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise TypeError("rows must be a list of dicts")
    seen, out, counts = set(), [], {}
    for i, raw in enumerate(rows):
        r = _fields(raw, ROW_FIELDS, f"row {i}")
        if not isinstance(r["id"], str) or r["id"] in seen:
            raise ValueError(f"row {i}: id must be a unique str")
        seen.add(r["id"])
        stream = _int(r["stream"], f"{r['id']} stream", 0, N_STREAMS - 1)
        d = _int(r["d"], f"{r['id']} d", 3, 5)
        if d not in DEPTHS:
            raise ValueError(f"{r['id']}: d must be 3 or 5")
        if not isinstance(r["outcomes"], list) or not r["outcomes"]:
            raise ValueError(f"{r['id']}: outcomes must be a non-empty list")
        outs = []
        for j, o in enumerate(r["outcomes"]):
            o = _fields(o, OUTCOME_FIELDS, f"{r['id']} outcome {j}")
            score = o["score"]
            if isinstance(score, bool) or not isinstance(score, Real) or not math.isfinite(score):
                raise ValueError(f"{r['id']} outcome {j}: score must be a finite number")
            profit = _int(o["profit"], f"{r['id']} outcome {j} profit", -(2**53), 2**53)
            if not isinstance(o["success"], bool):
                raise TypeError(f"{r['id']} outcome {j}: success must be a bool")
            if o["status"] != "completed":
                raise ValueError(f"{r['id']} outcome {j}: status must be 'completed'")
            outs.append((float(score), profit, o["success"]))
        picks = _fields_exact_arms(r["picks"], r["id"], len(outs), arm_names)
        counts[(stream, d)] = counts.get((stream, d), 0) + 1
        out.append({"id": r["id"], "stream": stream, "d": d, "outs": outs, "picks": picks})
    for s in range(N_STREAMS):
        for d, want in TASKS_PER_STREAM.items():
            if counts.get((s, d), 0) != want:
                raise ValueError(f"stream {s} d{d}: need exactly {want} tasks, got {counts.get((s, d), 0)}")
    return out


def _fields_exact_arms(picks: object, rid: str, n_actions: int, arm_names=ARMS) -> dict[str, list[int]]:
    if not isinstance(picks, Mapping) or set(picks) != set(arm_names):
        raise ValueError(f"{rid}: picks arms must be exactly {list(arm_names)}")
    out = {}
    for arm in arm_names:
        p = picks[arm]
        if not isinstance(p, list) or len(p) != len(CHECKPOINTS):
            raise ValueError(f"{rid} {arm}: picks must be a list of {len(CHECKPOINTS)} indices")
        out[arm] = [_int(a, f"{rid} {arm} pick", 0, n_actions - 1) for a in p]
    if len(set(out["rate"])) != 1:
        raise ValueError(f"{rid}: rate must make the same choice at every checkpoint")
    return out


def _percentile_interval(values: np.ndarray, draws: np.ndarray) -> list[float]:
    boot = values[draws].mean(axis=1)
    lo, hi = np.percentile(boot, (2.5, 97.5))
    return [float(lo), float(hi)]


def _metric(per_stream: np.ndarray, draws: np.ndarray) -> dict:
    return {
        "mean_diff": float(per_stream.mean()),
        "ci95": _percentile_interval(per_stream, draws),
        "stream_diffs": [float(x) for x in per_stream],
        "streams_better": int((per_stream > 0).sum()),
        "streams_worse": int((per_stream < 0).sum()),
        "streams_tie": int((per_stream == 0).sum()),
    }


def _stream_means(values: np.ndarray, stream: np.ndarray) -> np.ndarray:
    sums = np.bincount(stream, weights=values, minlength=N_STREAMS)
    return sums / np.bincount(stream, minlength=N_STREAMS)


def compare(rows: Sequence[Mapping], *, arm_names=ARMS, comparisons=CONTRASTS, primary=PRIMARY, factorial=True) -> dict:
    """Validate rows and return the per-(d, checkpoint) tables, paired contrasts and interaction."""
    data = _validate(rows, arm_names)
    draws = np.random.default_rng(SEED).integers(0, N_STREAMS, (DRAWS, N_STREAMS))
    cells = []
    for d in DEPTHS:
        sub = sorted((r for r in data if r["d"] == d), key=lambda r: (r["stream"], r["id"]))
        stream = np.array([r["stream"] for r in sub])
        best = [max(o[0] for o in r["outs"]) for r in sub]
        oracle = [min(j for j, o in enumerate(r["outs"]) if o[0] == b) for r, b in zip(sub, best)]
        for c, cp in enumerate(CHECKPOINTS):
            idx = {arm: [r["picks"][arm][c] for r in sub] for arm in arm_names}
            idx["oracle"] = oracle
            val = {
                col: {
                    "score": np.array([r["outs"][a][0] for r, a in zip(sub, ix)]),
                    "profit": np.array([r["outs"][a][1] for r, a in zip(sub, ix)], dtype=float),
                    "success": np.array([r["outs"][a][2] for r, a in zip(sub, ix)], dtype=float),
                }
                for col, ix in idx.items()
            }
            arms = {
                col: {
                    "n": len(sub),
                    "best_k": int((v["score"] == np.array(best)).sum()),
                    "reference_successes": int(v["success"].sum()),
                    "mean_score": float(v["score"].mean()),
                    "mean_profit": float(v["profit"].mean()),
                }
                for col, v in val.items()
            }
            contrasts = []
            for a, b in comparisons:
                sa, sb = val[a]["score"], val[b]["score"]
                ga, gb = val[a]["success"], val[b]["success"]
                entry = {
                    "name": f"{a}-{b}",
                    "primary": (d, cp, a, b) == primary,
                    "n": len(sub),
                    "task_wins": int((sa > sb).sum()),
                    "task_losses": int((sa < sb).sum()),
                    "task_ties": int((sa == sb).sum()),
                    "actions_changed": int(np.array(idx[a] != np.array(idx[b])).sum()),
                    "successes_gained": int(((ga == 1) & (gb == 0)).sum()),
                    "successes_lost": int(((ga == 0) & (gb == 1)).sum()),
                }
                for m in METRICS:
                    entry[m] = _metric(_stream_means(val[a][m] - val[b][m], stream), draws)
                contrasts.append(entry)
            inter = (
                {
                    m: _metric(
                        _stream_means(val["joint"][m] - val["task"][m] - val["rival"][m] + val["uniform"][m], stream),
                        draws,
                    )
                    for m in METRICS
                }
                if factorial
                else None
            )
            cells.append({"d": d, "checkpoint": cp, "arms": arms, "contrasts": contrasts, "interaction": inter})
    return {
        "streams": list(range(N_STREAMS)),
        "draws": DRAWS,
        "seed": SEED,
        "interaction_formula": "joint - task - rival + uniform (descriptive)" if factorial else None,
        "cells": cells,
    }
