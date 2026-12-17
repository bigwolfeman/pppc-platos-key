"""Independent calendar verifier, counterbalanced maps, repeated-item paired inference."""

import numpy as np

from .build import calendar


def mapping(small=False):
    rng = np.random.default_rng(20261701)
    maps = np.array([rng.permutation(np.tile(np.arange(4), 4)) for _ in range(2 if small else 32)])
    return ((maps[:, None, :] + np.arange(4)[None, :, None]) % 4).reshape(-1, 16)


def verify(items, small=False):
    policy = mapping(small)
    choices = np.array([calendar(v["start"]) for v in items], dtype="datetime64[D]")
    ref = np.busday_offset(np.array([a["start"] for a in items], dtype="datetime64[D]")[:, None], [1, 2, 4, 7])
    target = ref[np.arange(len(items)), policy[:, [a["intent"] for a in items]]]
    receipts = choices[None, :, :] == target[:, :, None]
    if (
        not np.all(ref == choices)
        or not np.all(receipts.sum(2) == 1)
        or not np.all(receipts.reshape(-1, 4, len(items), 4).sum(1) == 1)
    ):
        raise ValueError("unbalanced or wrong dates")
    return receipts.astype(np.int8)


def summary(items, scores, small=False):
    receipts = verify(items, small)
    target = receipts.argmax(2)
    ns = target.shape[0] // 4
    n = len(items)
    outside = target >= 2
    pos = np.array([u["position"] for u in items])
    topic = np.array([u["intent"] for u in items])
    order = np.lexsort((topic, pos))
    truth = target[:, order].reshape(-1, n // 2, 2)
    different = truth[:, :, 0] != truth[:, :, 1]
    draws = np.random.default_rng(0).integers(0, ns, (10000, ns))
    hits = {}
    out = {}
    effects = {}
    extra = {}
    for name, t in scores.items():
        if t.shape != receipts.shape or not np.isfinite(t).all():
            raise ValueError("prediction shape")
        hit = t.argmax(2) == target
        hits[name] = hit
        subset = (t[:, :, 2:].argmax(2) + 2 == target) & outside
        extra[name] = subset
        correct = hit[:, order].reshape(-1, n // 2, 2).all(2) & different
        out[name] = {
            "ok": int(hit.sum()),
            "rate": float(hit.mean()),
            "outside": int(subset.sum()),
            "both": int(correct.sum()),
            "indirect": int(hit[:, pos < 3].sum()),
            "contrast": int(hit[:, pos >= 3].sum()),
            "old_only": int((t[:, :, :2].argmax(2) == target).sum()),
        }
    if any(out[k]["rate"] != 0.25 for k in ["fixed", "native"]):
        raise ValueError("counterbalance gate")
    for k, h in hits.items():
        delta = hits["semantic"].astype(float) - h
        d = delta.reshape(ns, -1).mean(1)
        effects[k] = {
            "mean": float(d.mean()),
            "ci": np.percentile(d[draws].mean(1), [2.5, 97.5]).tolist(),
            "better": int(sum((delta > 0).ravel())),
            "worse": int(sum((delta < 0).ravel())),
            "up": int(sum(d > 0)),
            "down": int(sum(d < 0)),
        }
    dif = hits["semantic"].astype(float) - hits["lexical"]
    topic_delta = np.array([dif[:, topic // 2 == k].mean() for k in range(8)])
    external = extra["semantic"].reshape(ns, -1).mean(1) * 2 - 0.5
    return {
        "n": int(target.size),
        "outside_n": int(outside.sum()),
        "pairs": int(different.sum()),
        "arms": out,
        "effects": effects,
        "outside_gain": float(external.mean()),
        "outside_ci": np.percentile(external[draws].mean(1), [2.5, 97.5]).tolist(),
        "by_pair": topic_delta.tolist(),
        "topic_sensitivity": np.percentile(
            np.random.default_rng(0).choice(topic_delta, (10000, 8)).mean(1), [2.5, 97.5]
        ).tolist(),
    }
