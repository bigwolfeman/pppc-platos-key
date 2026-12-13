"""Held-out analysis for the score-only memory study (see PROTOCOL.md). Pure functions over test rows only.

``summarize(rows)`` is the locked entry point: it needs all 15 tier x arm cells, matched ids and metadata,
and the protocol's window and test counts. ``summarize_unlocked(rows)`` runs the identical code but skips only
the protocol size gates (window counts and test totals) so tiny synthetic fixtures can be analysed; its result
carries ``"locked": false`` and must not be reported as a study result. Both return JSON-ready dicts.

Each row is a dict with exactly the keys tier, arm, id, category, window, reward, form, kind. Extra or missing
keys are rejected so no outcome, trace or window label beyond these can enter by accident.

Intervals: 10,000 bootstrap draws, seed 0 (a fresh ``numpy.random.default_rng(0)`` per comparison), resampling
whole windows with replacement within each tier. Each draw's statistic is the paired net change (gains minus
losses) over the category's item count in the resampled windows, averaged equally over the tiers named by the
comparison. A draw where any tier has no eligible items is discarded and redrawn. The 95% percentile interval
(2.5 and 97.5, linear interpolation) is an assumption: the protocol fixes draws and seed but not the level.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

SEED = 0
N_BOOT = 10_000
LEVEL = 0.95
MAX_ATTEMPTS_FACTOR = 100  # attempts allowed per requested draw before giving up on eligibility

TIERS = (1, 2, 3)
ARMS = ("docs", "nearest", "rules", "recent", "failures")
CATEGORIES = ("hidden", "fully_specified")
FORMS = ("single", "legs", "lines")
KINDS = ("txn", "lim", "trf")
KEYS = frozenset({"tier", "arm", "id", "category", "window", "reward", "form", "kind"})

# Protocol sizes: windows per tier; test items per tier (by category, or "all" when only the total is stated).
PROTOCOL_EXPECTED: dict[str, Any] = {
    "windows": {1: 4, 2: 5, 3: 6},
    "tests": {1: {"hidden": 84, "fully_specified": 94}, 2: {"all": 387}, 3: {"all": 551}},
}

# Registered contrasts: test arm minus base arm. Only primary ones carry the protocol's main verdict.
# stat "mean": equal average of per-tier rates; "difference": rate(tiers[1]) - rate(tiers[0]).
COMPARISONS: tuple[dict[str, Any], ...] = (
    {
        "id": "l1_hidden_rules_vs_nearest",
        "tiers": (1,),
        "category": "hidden",
        "test": "rules",
        "base": "nearest",
        "stat": "mean",
        "predicted": "positive",
        "primary": True,
    },
    {
        "id": "l1_hidden_rules_vs_docs",
        "tiers": (1,),
        "category": "hidden",
        "test": "rules",
        "base": "docs",
        "stat": "mean",
        "predicted": "positive",
        "primary": False,
    },
    {
        "id": "l1_fully_specified_rules_vs_failures",
        "tiers": (1,),
        "category": "fully_specified",
        "test": "rules",
        "base": "failures",
        "stat": "mean",
        "predicted": "positive",
        "primary": False,
    },
    {
        "id": "l23_hidden_recent_vs_rules",
        "tiers": (2, 3),
        "category": "hidden",
        "test": "recent",
        "base": "rules",
        "stat": "mean",
        "predicted": "positive",
        "primary": True,
    },
    {
        "id": "l2_hidden_recent_vs_rules",
        "tiers": (2,),
        "category": "hidden",
        "test": "recent",
        "base": "rules",
        "stat": "mean",
        "predicted": "positive",
        "primary": False,
    },
    {
        "id": "l3_hidden_recent_vs_rules",
        "tiers": (3,),
        "category": "hidden",
        "test": "recent",
        "base": "rules",
        "stat": "mean",
        "predicted": "positive",
        "primary": False,
    },
    {
        "id": "l3_minus_l2_hidden_recent_vs_rules",
        "tiers": (2, 3),
        "category": "hidden",
        "test": "recent",
        "base": "rules",
        "stat": "difference",
        "predicted": "positive",
        "primary": False,
    },
    {
        "id": "l23_fully_specified_recent_vs_rules",
        "tiers": (2, 3),
        "category": "fully_specified",
        "test": "recent",
        "base": "rules",
        "stat": "mean",
        "predicted": "negative",
        "primary": False,
    },
)


class ScoreMemoryGateError(ValueError):
    """One or more protocol gates failed; ``.failures`` lists them. Stop and keep the run as invalid."""

    def __init__(self, failures: list[str]):
        self.failures = list(failures)
        shown = "; ".join(self.failures[:10])
        more = f" (+{len(self.failures) - 10} more)" if len(self.failures) > 10 else ""
        super().__init__(f"{len(self.failures)} gate failure(s): {shown}{more}")


# ---------------------------------------------------------------- validation
def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _check_rows(rows: Any) -> list[dict]:
    if isinstance(rows, (str, bytes, dict)) or not isinstance(rows, Iterable):
        raise ScoreMemoryGateError(["rows must be a list of dicts"])
    rows = list(rows)
    errs: list[str] = []
    if not rows:
        errs.append("no rows")
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            errs.append(f"row {i}: not a dict")
            continue
        keys = set(r)
        if keys != KEYS:
            errs.append(f"row {i}: keys differ (missing {sorted(KEYS - keys)}, extra {sorted(keys - KEYS)})")
            continue
        bad = []
        if not (_is_int(r["tier"]) and r["tier"] in TIERS):
            bad.append("tier")
        if r["arm"] not in ARMS or not isinstance(r["arm"], str):
            bad.append("arm")
        if not (isinstance(r["id"], str) and r["id"]):
            bad.append("id")
        if r["category"] not in CATEGORIES or not isinstance(r["category"], str):
            bad.append("category")
        if not (_is_int(r["window"]) and r["window"] >= 0):
            bad.append("window")
        if not (_is_int(r["reward"]) and r["reward"] in (0, 1)):
            bad.append("reward")
        if r["form"] not in FORMS or not isinstance(r["form"], str):
            bad.append("form")
        if r["kind"] not in KINDS or not isinstance(r["kind"], str):
            bad.append("kind")
        if bad:
            errs.append(f"row {i}: invalid {', '.join(bad)}")
        if len(errs) >= 50:
            break
    if errs:
        raise ScoreMemoryGateError(errs)
    return rows


def _index(rows: list[dict]) -> tuple[dict, dict]:
    """-> (meta[tier][id] = (category, window, form, kind), reward[tier][arm][id]); raises on gate failures."""
    errs: list[str] = []
    reward: dict[int, dict[str, dict[str, int]]] = {t: {a: {} for a in ARMS} for t in TIERS}
    meta_by_arm: dict[int, dict[str, dict[str, tuple]]] = {t: {a: {} for a in ARMS} for t in TIERS}
    for r in rows:
        t, a, i = r["tier"], r["arm"], r["id"]
        if i in reward[t][a]:
            errs.append(f"duplicate id {i!r} in tier {t} arm {a}")
            continue
        reward[t][a][i] = r["reward"]
        meta_by_arm[t][a][i] = (r["category"], r["window"], r["form"], r["kind"])
    for t in TIERS:
        for a in ARMS:
            if not reward[t][a]:
                errs.append(f"missing cell tier {t} arm {a}")
    if errs:
        raise ScoreMemoryGateError(errs)
    meta: dict[int, dict[str, tuple]] = {}
    for t in TIERS:
        ref = meta_by_arm[t]["docs"]
        meta[t] = ref
        for a in ARMS:
            ids = set(meta_by_arm[t][a])
            if ids != set(ref):
                miss, extra = sorted(set(ref) - ids)[:3], sorted(ids - set(ref))[:3]
                errs.append(f"tier {t} arm {a}: ids differ from docs (missing {miss}, extra {extra})")
                continue
            for i, m in meta_by_arm[t][a].items():
                if m != ref[i]:
                    errs.append(f"tier {t} arm {a} id {i!r}: metadata {m} != docs {ref[i]}")
                    break
        wins = sorted({m[1] for m in ref.values()})
        if wins != list(range(len(wins))):
            errs.append(f"tier {t}: windows {wins} are not contiguous from 0")
    if errs:
        raise ScoreMemoryGateError(errs)
    return meta, reward


def _check_expected(meta: dict, expected: dict) -> None:
    errs: list[str] = []
    for t in TIERS:
        wins = {m[1] for m in meta[t].values()}
        if len(wins) != expected["windows"][t]:
            errs.append(f"tier {t}: {len(wins)} windows, expected {expected['windows'][t]}")
        want = expected["tests"][t]
        got = {c: sum(1 for m in meta[t].values() if m[0] == c) for c in CATEGORIES}
        got["all"] = len(meta[t])
        for key, n in want.items():
            if got[key] != n:
                errs.append(f"tier {t}: {got[key]} {key} tests, expected {n}")
    if errs:
        raise ScoreMemoryGateError(errs)


# ---------------------------------------------------------------- counts
def _cnt(k: int, n: int) -> dict:
    return {"k": k, "n": n, "score": (k / n) if n else None}


def _block(items: list[tuple[str, tuple, int]], windows: list[int]) -> dict:
    """items: (id, meta, reward). Counts of correct/total overall, by window, by form and by kind."""

    def tally(pred) -> dict:
        sel = [x for x in items if pred(x)]
        return _cnt(sum(x[2] for x in sel), len(sel))

    return {
        "total": tally(lambda x: True),
        "windows": {str(w): tally(lambda x, w=w: x[1][1] == w) for w in windows},
        "forms": {f: tally(lambda x, f=f: x[1][2] == f) for f in FORMS},
        "kinds": {k: tally(lambda x, k=k: x[1][3] == k) for k in KINDS},
    }


def _counts(meta: dict, reward: dict) -> dict:
    out: dict[str, Any] = {}
    for t in TIERS:
        windows = sorted({m[1] for m in meta[t].values()})
        out[str(t)] = {}
        for a in ARMS:
            items = [(i, meta[t][i], reward[t][a][i]) for i in sorted(meta[t])]
            cell = {"all": _block(items, windows)}
            for c in CATEGORIES:
                cell[c] = _block([x for x in items if x[1][0] == c], windows)
            out[str(t)][a] = cell
    return out


# ---------------------------------------------------------------- paired contrasts
def _pair(rows: list[tuple[int, int]]) -> dict:
    """rows: (base_reward, test_reward). Gains: base wrong, test right. Losses: base right, test wrong."""
    n = len(rows)
    gains = sum(1 for b, x in rows if b == 0 and x == 1)
    losses = sum(1 for b, x in rows if b == 1 and x == 0)
    return {
        "n": n,
        "base_k": sum(b for b, _ in rows),
        "test_k": sum(x for _, x in rows),
        "gains": gains,
        "losses": losses,
        "net": gains - losses,
        "both_right": sum(1 for b, x in rows if b == 1 and x == 1),
        "both_wrong": sum(1 for b, x in rows if b == 0 and x == 0),
        "rate": ((gains - losses) / n) if n else None,
    }


def _paired(meta_t: dict, rew_t: dict, base: str, test: str, category: str | None) -> dict:
    ids = [i for i in sorted(meta_t) if category is None or meta_t[i][0] == category]
    pairs = {i: (rew_t[base][i], rew_t[test][i]) for i in ids}
    windows = sorted({m[1] for m in meta_t.values()})
    return {
        "total": _pair(list(pairs.values())),
        "windows": {str(w): _pair([pairs[i] for i in ids if meta_t[i][1] == w]) for w in windows},
        "forms": {f: _pair([pairs[i] for i in ids if meta_t[i][2] == f]) for f in FORMS},
        "kinds": {k: _pair([pairs[i] for i in ids if meta_t[i][3] == k]) for k in KINDS},
    }


def _vs_docs(meta: dict, reward: dict) -> dict:
    out: dict[str, Any] = {}
    for t in TIERS:
        out[str(t)] = {}
        for a in ARMS:
            if a == "docs":
                continue
            out[str(t)][a] = {"all": _paired(meta[t], reward[t], "docs", a, None)}
            for c in CATEGORIES:
                out[str(t)][a][c] = _paired(meta[t], reward[t], "docs", a, c)
    return out


# ---------------------------------------------------------------- bootstrap
def _bootstrap(per_tier: list[tuple[np.ndarray, np.ndarray]], stat: str) -> tuple[np.ndarray, int]:
    """per_tier: [(n_by_window, net_by_window)] -> (N_BOOT statistics, number of discarded draws)."""
    rng = np.random.default_rng(SEED)
    stats = np.empty(N_BOOT)
    done = discarded = attempts = 0
    limit = N_BOOT * MAX_ATTEMPTS_FACTOR
    while done < N_BOOT:
        attempts += 1
        if attempts > limit:
            raise ScoreMemoryGateError(["bootstrap: too few eligible draws (denominators nearly empty)"])
        rates = []
        for n_w, net_w in per_tier:
            idx = rng.integers(0, len(n_w), size=len(n_w))
            n = n_w[idx].sum()
            if n == 0:
                rates = None
                break
            rates.append(net_w[idx].sum() / n)
        if rates is None:
            discarded += 1
            continue
        stats[done] = (rates[1] - rates[0]) if stat == "difference" else sum(rates) / len(rates)
        done += 1
    return stats, discarded


def _verdict(lo: float, hi: float, predicted: str) -> str:
    if predicted == "positive":
        return "supported" if lo > 0 else "contradicted" if hi < 0 else "inconclusive"
    return "supported" if hi < 0 else "contradicted" if lo > 0 else "inconclusive"


def _comparison(spec: dict, meta: dict, reward: dict) -> dict:
    cat, per_tier, tiers_out, errs = spec["category"], [], {}, []
    for t in spec["tiers"]:
        p = _paired(meta[t], reward[t], spec["base"], spec["test"], cat)
        if p["total"]["n"] == 0:
            errs.append(f"{spec['id']}: tier {t} has no {cat} items (empty denominator)")
            continue
        wins = sorted(p["windows"], key=int)
        per_tier.append(
            (
                np.array([p["windows"][w]["n"] for w in wins], dtype=float),
                np.array([p["windows"][w]["net"] for w in wins], dtype=float),
            )
        )
        tiers_out[str(t)] = {
            "rate": p["total"]["rate"],
            "total": p["total"],
            "windows": p["windows"],
            "forms": p["forms"],
            "kinds": p["kinds"],
        }
    if errs:
        raise ScoreMemoryGateError(errs)
    rates = [tiers_out[str(t)]["rate"] for t in spec["tiers"]]
    observed = (rates[1] - rates[0]) if spec["stat"] == "difference" else sum(rates) / len(rates)
    stats, discarded = _bootstrap(per_tier, spec["stat"])
    lo, hi = (float(v) for v in np.percentile(stats, [100 * (1 - LEVEL) / 2, 100 * (1 + LEVEL) / 2]))
    return {
        "id": spec["id"],
        "primary": spec["primary"],
        "category": cat,
        "test": spec["test"],
        "base": spec["base"],
        "tiers": list(spec["tiers"]),
        "stat": spec["stat"],
        "predicted": spec["predicted"],
        "observed": observed,
        "lower": lo,
        "upper": hi,
        "boot_mean": float(stats.mean()),
        "draws": N_BOOT,
        "discarded_draws": discarded,
        "verdict": _verdict(lo, hi, spec["predicted"]),
        "by_tier": tiers_out,
    }


# ---------------------------------------------------------------- entry points
def _summarize(rows: Any, expected: dict | None) -> dict:
    rows = _check_rows(rows)
    meta, reward = _index(rows)
    if expected is not None:
        _check_expected(meta, expected)
    comparisons = {s["id"]: _comparison(s, meta, reward) for s in COMPARISONS}
    return {
        "locked": expected is not None,
        "protocol": {
            "seed": SEED,
            "draws": N_BOOT,
            "level": LEVEL,
            "tiers": list(TIERS),
            "arms": list(ARMS),
            "categories": list(CATEGORIES),
            "unit": "whole windows within tier",
            "expected": None
            if expected is None
            else {
                "windows": {str(t): n for t, n in expected["windows"].items()},
                "tests": {str(t): v for t, v in expected["tests"].items()},
            },
        },
        "gates": {
            "rows_valid": True,
            "cells_15": True,
            "no_duplicate_ids": True,
            "ids_and_metadata_matched": True,
            "windows_contiguous": True,
            "nonempty_denominators": True,
            "protocol_sizes": True if expected is not None else "skipped",
        },
        "n_rows": len(rows),
        "tests": {
            str(t): {
                "all": len(meta[t]),
                **{c: sum(1 for m in meta[t].values() if m[0] == c) for c in CATEGORIES},
                "windows": len({m[1] for m in meta[t].values()}),
            }
            for t in TIERS
        },
        "counts": _counts(meta, reward),
        "vs_docs": _vs_docs(meta, reward),
        "comparisons": comparisons,
    }


def summarize(rows: Any) -> dict:
    """Locked analysis of the test rows; raises ``ScoreMemoryGateError`` on any failed gate."""
    return _summarize(rows, PROTOCOL_EXPECTED)


def summarize_unlocked(rows: Any) -> dict:
    """Same analysis without the protocol size gates, for tiny synthetic fixtures only (``locked`` is false)."""
    return _summarize(rows, None)
