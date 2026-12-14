"""Post-hoc, cross-stream algebraic gate test. See NOTES.md."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from lab.binding.data import materials
from lab.voice_transfer.prepare import read


def inputs(z, arm):
    raw = np.asarray([r["scores"]["native"]["logits"] for r in z])
    r = np.array([s["ideal"][arm] for s in z])
    m = raw[:, 1] - raw[:, 0]
    return m, r


def fit(m, r, y):
    parent = m > 0
    alt = r > 0
    choices = []
    for cue, signal in enumerate((abs(r), -abs(m))):
        thresholds = np.r_[-np.inf, np.unique(signal)]
        active = signal[None, :] > thresholds[:, None]
        pred = np.where(active, alt, parent)
        for i, n in enumerate((pred == y).sum(1)):
            choices.append((-int(n), int((pred[i] != parent).sum()), cue, -thresholds[i]))
    _, _, cue, negative = min(choices)
    grid = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
    scale = max(grid, key=lambda c: ((m + c * r > 0) == y).sum())
    return int(cue), -negative, scale


def apply(m, r, cue, t, scale):
    use = (abs(r) if cue == 0 else -abs(m)) > t
    return {
        "gate": np.where(use, r > 0, m > 0),
        "scale": m + scale * r > 0,
        "sum": m + r > 0,
        "parent": m > 0,
        "branch": r > 0,
    }


def run(root, arm):
    data = materials()
    z = {x["id"]: x for x in read(root / "write/fit.json")}
    q = {x["id"]: x for x in read(root / "read/rows.json")}
    stats = {}
    models = []
    held = []
    for f in range(32):
        train = [r for r in data["practice"] if r["family"] != f]
        assert len(train) == 372
        m, r = inputs([z[t["id"]] for t in train], arm)
        y = np.array([t["gold"] for t in train])
        cfg = fit(m, r, y)
        models.append(cfg)
        tasks = [t for t in data["truth"] if t["family"] == f]
        test = [q[t["id"]] for t in tasks]
        m, r = inputs(test, arm)
        pred = apply(m, r, *cfg)
        pred["actual"] = np.array([t["scores"][arm]["logits"][1] > t["scores"][arm]["logits"][0] for t in test])
        held.extend([{"case": t, "answers": {k: int(v[i]) for k, v in pred.items()}} for i, t in enumerate(tasks)])
    for method in held[0]["answers"]:
        counts = {}
        stats[method] = counts
        for kind, g in [("conflict", 0), ("conflict", 1), ("agree", 0), ("unrelated", 0)]:
            subset = [h for h in held if h["case"]["kind"] == kind and h["case"]["group"] == g]

            def ok(a, sub=subset):
                return np.array([h["answers"][a] == h["case"]["gold"] for h in sub]).reshape(32, 4)

            correct = ok(method)
            base = ok("actual")
            counts[kind + str(g)] = {
                "singles": int(correct.sum()),
                "quartets": int(correct.all(1).sum()),
                "fix": int((correct & ~base).sum()),
                "break": int((base & ~correct).sum()),
            }
    return {
        "counts": stats,
        "choice": dict(Counter(("correction" if x[0] == 0 else "host") for x in models)),
        "cutoffs": [float(v) if np.isfinite(v) else None for _, v, _ in models],
        "scales": [float(v) for _, _, v in models],
    }


if __name__ == "__main__":
    print(json.dumps({a: run(Path(sys.argv[1]), a) for a in ["warm_diff", "warm_ce"]}, indent=2, sort_keys=True))
