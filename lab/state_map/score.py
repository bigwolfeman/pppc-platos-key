"""Paired empirical stream effects; privileged, outcome-defined within-stream reversals are diagnostic."""

from collections import defaultdict
from itertools import combinations

import numpy as np

from lab.voice_transfer.prepare import require

from . import parser

ARMS = ("learned", "random", "full", "sham", "contrast", "parsed", "identity", "exact_action", "exact_context", "rate")


def swaps(rows, weights, values, draws, arm):
    groups = defaultdict(lambda: [[], []])
    summary = np.zeros((len(weights), 2))
    matched = []
    for i, t in enumerate(rows):
        for j, k in combinations(range(len(t["crops"])), 2):
            u, v = t["outcomes"][j]["score"], t["outcomes"][k]["score"]
            if u != v:
                groups[t["stream"], t["crops"][j], t["crops"][k]][int(u < v)].append((t["id"], i, j, k))
    for (s, c, d), (first, last) in groups.items():
        for one, two in zip(sorted(first), sorted(last), strict=False):
            which = [one, two]
            x = [values[i][[j, k]] for _, i, j, k in which]
            w = weights[s]
            original = []
            altered = []
            delta = 0.0
            for l, (_, i, j, k) in enumerate(which):
                orig = x[l] @ w
                changed = parser.transplant(x[l], x[1 - l]) @ w
                np.testing.assert_allclose(orig, np.array(rows[i]["scores"][arm])[[j, k]], rtol=1e-9, atol=1e-10)
                a = int(np.argmax(orig))
                b = int(np.argmax(changed))
                original.append(a)
                altered.append(b)
                outcomes = rows[i]["outcomes"]
                delta += outcomes[[j, k][a]]["score"] - outcomes[[j, k][b]]["score"]
            summary[s] += (delta, 2)
            matched.append(
                {"stream": s, "ids": [one[0], two[0]], "pair": [c, d], "base": original, "swap": altered, "loss": delta}
            )
    if not matched:
        return {"n": 0}, matched
    sums = summary[draws].sum(1)
    valid = sums[:, 1] > 0
    out = {
        "n": len(matched),
        "streams": int(sum(summary[:, 1] > 0)),
        "mean_loss": float(summary[:, 0].sum() / summary[:, 1].sum()),
        "ci": np.percentile(sums[valid, 0] / sums[valid, 1], [2.5, 97.5]).tolist(),
        "draws": int(valid.sum()),
        "changed": sum(sum(i != j for i, j in zip(r["base"], r["swap"], strict=True)) for r in matched),
    }
    for k in ("base", "swap"):
        out[k] = {
            "both": sum(r[k] == [0, 1] for r in matched),
            "correct": sum((r[k][0] == 0) + (r[k][1] == 1) for r in matched),
        }
    return out, matched


def compare(rows, nstreams=32, per=16):
    require(
        len(rows) == len({t["id"] for t in rows}) == nstreams * per
        and [r["stream"] for r in rows] == [i for i in range(nstreams) for _ in range(per)],
        "coverage",
    )
    for t in rows:
        n = len(t["outcomes"])
        require(
            n > 1 and t["crops"] == sorted(set(t["crops"])) and len(t["crops"]) == n and set(t["scores"]) == set(ARMS),
            "identity",
        )
        require(
            all(len(v) == n and np.isfinite(v).all() for v in t["scores"].values())
            and all(z["status"] == "completed" and np.isfinite(z["score"]) for z in t["outcomes"]),
            "invalid action",
        )
    draws = np.random.default_rng(0).integers(0, nstreams, (10000, nstreams))
    summaries = {}
    vals = {}
    picks = {}
    for a in (*ARMS, "oracle"):
        picks[a] = np.array(
            [np.argmax(t["scores"][a] if a != "oracle" else [z["score"] for z in t["outcomes"]]) for t in rows]
        )
        out = [r["outcomes"][j] for r, j in zip(rows, picks[a], strict=True)]
        vals[a] = np.array([z["score"] for z in out])
        summaries[a] = {
            "score": float(vals[a].mean()),
            "mean_profit": float(np.mean([z["profit"] for z in out])),
            "reference": sum(z["success"] for z in out),
            "best": sum(z["score"] == max(t["score"] for t in r["outcomes"]) for r, z in zip(rows, out, strict=True)),
        }
    contrasts = {}
    for a, b in [("learned", k) for k in ARMS[1:]] + [
        ("parsed", "identity"),
        ("parsed", "full"),
        ("contrast", "random"),
        ("contrast", "full"),
        ("exact_action", "exact_context"),
    ]:
        z = vals[a] - vals[b]
        v = z.reshape(nstreams, per).mean(1)
        contrasts[a + "-" + b] = {
            "mean": float(v.mean()),
            "ci": np.percentile(v[draws].mean(1), [2.5, 97.5]).tolist(),
            "better": int(sum(z > 0)),
            "worse": int(sum(z < 0)),
            "tied": int(sum(z == 0)),
            "changed": int(sum(picks[a] != picks[b])),
            "streams": v.tolist(),
        }
    return {"arms": summaries, "contrasts": contrasts}
