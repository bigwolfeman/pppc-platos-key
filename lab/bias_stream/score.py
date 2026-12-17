"""Evaluator only. Balanced and skewed worlds are coupled by category permutation."""

import numpy as np

from lab.deadline.build import calendar

from . import core

STRATA = ("balanced", "noisy", "skewed", "skewed_noisy")


def labels(items, i, small):
    counts = [[2] * 4, [5, 1, 1, 1]] if small else [[20, 19, 19, 19], [50, 9, 9, 9]]
    perm = np.random.default_rng([20261722, i]).permutation(sum(counts[0]))
    t = np.array([r["intent"] for r in items])
    dates = np.array([calendar(r["start"]) for r in items], dtype="datetime64[D]")
    expected = np.busday_offset(np.array([r["start"] for r in items], dtype="datetime64[D]")[:, None], [1, 2, 4, 7])
    assert np.array_equal(expected, dates)
    y = []
    for c in counts:
        actions = np.repeat(np.arange(4), c)[perm][t]
        assert np.array_equal(np.bincount(actions), np.array(c) * (4 if small else 8))
        mapped = (actions + np.arange(4)[:, None]) % 4
        truth = expected[np.arange(len(t)), mapped]
        hits = dates[None] == truth[:, :, None]
        assert np.all(hits.sum(-1) == 1) and np.all(hits.sum(0) == 1)
        y.extend([hits.argmax(2)] * 2)
    return np.vstack(y)


def schedule(i, n):
    return np.random.default_rng([20261723, i]).permutation(n), np.random.default_rng([20261724, i]).random((n, 3))


def paired(delta):
    n = len(delta)
    v = delta.reshape(n, -1).mean(1)
    draws = np.random.default_rng(0).choice(v, (10000, n))
    return {
        "mean": float(v.mean()),
        "ci": np.percentile(draws.mean(1), [2.5, 97.5]).tolist(),
        "up": int(sum(v > 0)),
        "down": int(sum(v < 0)),
        "wins": int((delta > 0).sum()),
        "losses": int((delta < 0).sum()),
    }


def report(hits, serving, prefixes):
    # shapes blocks × prefixes × policies × 16 for holdout; blocks × policies × 16 for cumulative practice
    out = {}
    diffs = []
    for j, name in enumerate(STRATA):
        section = slice(j * 4, j * 4 + 4)
        out[name] = {}
        for i, p in enumerate(prefixes):
            evals = hits[:, i, :, section, :]
            train = serving[:, :, section, :p]
            summary = {
                k: {"held": int(evals[:, h].sum()), "served": int(train[:, h].sum())} for h, k in enumerate(core.NAMES)
            }
            effects = {}
            for a, b in [
                ("eps1_zero", "eps1"),
                ("eps316_zero", "eps316"),
                ("sample1_zero", "sample1"),
                ("sample316_zero", "sample316"),
                ("eps1_zero", "sample1_zero"),
                ("eps1", "sample1"),
                ("eps1_zero", "positive_zero"),
                ("eps1_zero", "fixed"),
                ("eps1_zero", "context"),
                ("shadow_zero", "eps1"),
                ("eps1_zero", "shadow_on"),
            ]:
                left, right = map(core.NAMES.index, (a, b))
                delta = evals[:, left].astype(int) - evals[:, right]
                s = paired(delta)
                if a == "eps1_zero" and b == "eps1" and p == prefixes[-1]:
                    diffs.append(delta)
                if not (a.startswith("shadow") or b.startswith("shadow")):
                    s["practice"] = paired(train[:, left].astype(int) - train[:, right])
                effects[a + "-" + b] = s
            out[name][str(p)] = {"counts": summary, "effects": effects}
    return {"results": out, "interaction": paired(diffs[0] - diffs[2]), "blocks": len(hits), "prefixes": list(prefixes)}
