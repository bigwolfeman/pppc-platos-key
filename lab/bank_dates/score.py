"""Calendar checks and uncertainty over workspace maps, conditional on the fixed corpus."""

import numpy as np

from lab.deadline.build import calendar


def receipts(items, small):
    n = 8 if small else 77
    blocks = 2 if small else 32
    rng = np.random.default_rng(20261713)
    maps = np.stack([rng.permutation(np.arange(n) % 4) for _ in range(blocks)])
    maps = ((maps[:, None, :] + np.arange(4)[None, :, None]) % 4).reshape(-1, n)
    starts = np.array([t["start"] for t in items], dtype="datetime64[D]")
    expected = np.busday_offset(starts[:, None], [1, 2, 4, 7])
    candidates = np.array([calendar(t["start"]) for t in items], dtype="datetime64[D]")
    truth = expected[np.arange(len(items)), maps[:, [t["intent"] for t in items]]]
    y = candidates[None, :, :] == truth[:, :, None]
    if (
        not np.array_equal(expected, candidates)
        or not np.all(y.sum(2) == 1)
        or not np.all(y.reshape(blocks, 4, len(items), 4).sum(1) == 1)
    ):
        raise ValueError("calendar")
    return y.astype("i1")


def report(picks, items, small):
    y = receipts(items, small).argmax(2)
    b = len(y) // 4
    n = 8 if small else 77
    draw = np.random.default_rng(0).integers(0, b, (10000, b))
    groups = np.array([t["intent"] for t in items])
    out = {}
    hit = {}
    effects = {}
    for k, x in picks.items():
        if x.shape != y.shape or x.min() < 0 or x.max() > 3:
            raise ValueError("order")
        h = x == y
        if k.endswith("_outside"):
            out[k] = {"ok": int((h & (y >= 2)).sum()), "n": int((y >= 2).sum())}
            continue
        hit[k] = h
        out[k] = {"ok": int(h.sum()), "n": int(h.size), "rate": float(h.mean())}
    if out["fixed"]["rate"] != 0.25:
        raise ValueError("constant")
    for k, h in hit.items():
        delta = hit["head"].astype(float) - h
        v = delta.reshape(b, -1).mean(1)
        per = delta.mean(0)
        values = [float(per[groups == j].mean()) for j in range(n)]
        effects[k] = {
            "mean": float(v.mean()),
            "ci": np.percentile(v[draw].mean(1), [2.5, 97.5]).tolist(),
            "better": int((delta > 0).sum()),
            "worse": int((delta < 0).sum()),
            "up": int(sum(v > 0)),
            "down": int(sum(v < 0)),
            "intent_sensitivity": np.percentile(
                np.random.default_rng(0).choice(values, (10000, n)).mean(1), [2.5, 97.5]
            ).tolist(),
            "per_intent": values,
        }
    return {"arms": out, "head_minus": effects}
