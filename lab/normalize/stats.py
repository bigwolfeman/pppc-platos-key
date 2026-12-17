"""Stream-level paired statistics. The stream is the unit; records are never resampled."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

METRICS = {
    "rate": ("ok", "n"),
    "e0_rate": ("e0_ok", "e0_n"),
    "ad_rate": ("ad_ok", "ad_n"),
    "af_rate": ("af_ok", "af_n"),
    "inf_rate": ("inf_ok", "inf_n"),
    "false_change": ("fc", "e0_n"),
    "hs_rate": ("hs_ok", "n"),
    "pair_rate": ("pair_ok", "pair_n"),
}


def load(path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def table(rows):
    t = {}
    for r in rows:
        t[(r["regime"], r["arm"], r["B"], r["stream"])] = r
    return t


def vec(t, regime, arm, B, metric, streams):
    num, den = METRICS[metric]
    out = []
    for s in streams:
        r = t[(regime, arm, B, s)]
        out.append(r[num] / r[den] if r[den] else np.nan)
    return np.array(out)


def boot_ci(d: np.ndarray, reps=10000, seed=0):
    d = d[~np.isnan(d)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(reps, len(d)))
    m = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired(t, regime, a, Ba, b, Bb, metric, streams):
    """arm a at budget Ba minus arm b at budget Bb on `metric`."""
    d = vec(t, regime, a, Ba, metric, streams) - vec(t, regime, b, Bb, metric, streams)
    ok = ~np.isnan(d)
    mean, lo, hi = boot_ci(d)
    return {"a": a, "Ba": Ba, "b": b, "Bb": Bb, "metric": metric, "regime": regime, "mean": mean, "lo": lo, "hi": hi,
            "k_pos": int((d[ok] > 0).sum()), "k_neg": int((d[ok] < 0).sum()), "n": int(ok.sum())}


def mean_rate(t, regime, arm, B, metric, streams):
    v = vec(t, regime, arm, B, metric, streams)
    return float(np.nanmean(v))


def fmt(p):
    return (f"{p['a']}@{p['Ba']} - {p['b']}@{p['Bb']} [{p['metric']}, {p['regime']}]: {p['mean']:+.4f} "
            f"[{p['lo']:+.4f}, {p['hi']:+.4f}], positive in {p['k_pos']}/{p['n']} streams, negative {p['k_neg']}/{p['n']}")
