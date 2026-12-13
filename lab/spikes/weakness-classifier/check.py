"""CPU-only reanalysis. See NOTES.md for definitions and validity limits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from platokey.stats import auroc, paired_diff

ROOT = Path(__file__).resolve().parents[2] / "experiments/results"


def rows(path, field=None, value=None):
    data = [r for r in map(json.loads, (ROOT / path).read_text().splitlines()) if field is None or r[field] == value]
    return sorted(
        data,
        key=lambda r: (r["family"], r.get("index", 0), r.get("criterion", 0), r.get("move", 0), r.get("active", 0)),
    )


def features(a, b):
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or not np.isfinite([a, b]).all():
        raise ValueError("three finite scores per decision required")

    def logp(z):
        centered = z - z.max(1, keepdims=True)
        return centered - np.log(np.exp(centered).sum(1, keepdims=True))

    lp, lq = logp(a), logp(b)
    i = np.arange(len(a))
    old = a.argmax(1)
    new = b.argmax(1)
    surprise = -lp[i, old]
    drop = np.exp(lp[i, old]) - np.exp(lq[i, old])
    change = old != new
    return old, new, np.column_stack((surprise, drop, change)), lq[i, new] > lp[i, old]


def ridge(x, y, test):
    if len(y) == 0:
        raise ValueError("no training labels")
    m = x.mean(0)
    s = x.std(0)
    s[s == 0] = 1
    xx = (x - m) / s
    w = np.linalg.solve(xx.T @ xx + np.eye(x.shape[1]), xx.T @ (y - y.mean()))
    return y.mean() + (test - m) / s @ w


def crossfit(x, wrong, r, domain):
    score = np.zeros(len(x))
    gain = np.zeros(len(x))
    flip = x[:, 2] > 0
    if len(set(domain)) < 2:
        raise ValueError("need disjoint domains")
    for d in sorted(set(domain)):
        tr = domain != d
        te = ~tr
        score[te] = ridge(x[tr], wrong[tr], x[te])
        gain[te] = ridge(x[tr & flip], r[tr & flip], x[te])
    return score, gain


def count(selected, r):
    v = r[selected]
    return {
        "n": len(v),
        "fix": int((v == 1).sum()),
        "harm": int((v == -1).sum()),
        "neutral": int((v == 0).sum()),
        "net": int(v.sum()),
    }


def evaluate(data, before, after, training=None):
    a, b = (np.asarray([row["logits"][k] for row in data], float) for k in (before, after))
    y = np.array([row["gold"] for row in data])
    old, new, x, stronger = features(a, b)
    wrong = (old != y).astype(int)
    r = wrong - (new != y).astype(int)
    flip = old != new
    out = {
        "n": len(y),
        "wrong": int(wrong.sum()),
        "after_wrong": int((new != y).sum()),
        "all_r": count(np.arange(len(y)), r),
    }
    train = (x[flip], r[flip])
    scores = {"S": x[:, 0], "D": x[:, 1], "first_change": x[:, 2]}
    if training is not None:
        gain = ridge(*training, x)
    else:
        domain = np.array([row["family"].split("/")[0] for row in data])
        fam = np.array([row["family"] for row in data])
        families = sorted(set(fam))
        groups = np.array([np.flatnonzero(fam == f) for f in families])
        scores["readout"], gain = crossfit(x, wrong, r, domain)
        out["available"] = int(wrong[groups].any(1).sum())
        out["size"] = groups.shape[1]
        out["one"] = {}
        selections = {}
        for k, z in scores.items():
            pick = groups[np.arange(len(groups)), z[groups].argmax(1)]
            selections[k] = wrong[pick]
            out["one"][k] = {
                **count(pick, r),
                "errors": int(wrong[pick].sum()),
                "ties": int(((z[groups] == z[groups].max(1, keepdims=True)).sum(1) > 1).sum()),
            }
        out["readout_minus_drop"] = paired_diff(selections["readout"], selections["D"])
        out["mean_random_errors"] = float(wrong[groups].mean(1).sum())
        out["gate_minus_all"] = paired_diff((r * (gain > 0))[groups].mean(1), r[groups].mean(1))
    out["gates"] = {
        k: count(mask, r)
        for k, mask in [
            ("all_changes", flip),
            ("higher_confidence", flip & stronger),
            ("positive_readout", flip & (gain > 0)),
        ]
    }
    out["auroc"] = {}
    for name, z in scores.items():
        out["auroc"][name] = {}
        for k, mask in [("all", np.ones(len(y), bool)), ("disagreements", flip)]:
            pos = z[mask & (wrong == 1)]
            neg = z[mask & (wrong == 0)]
            out["auroc"][name][k] = auroc(pos, neg) if len(pos) and len(neg) else None
    return out, train


def run():
    nums = rows("2026-12-11-local-reference-transfer/future/rows.jsonl", "group", "primary")
    sources = rows("2026-12-11-authority-follows-evidence/registered/rows.jsonl", "view", "semantic")
    claims = rows("2026-12-11-reasons-across-actions/registered/latent.jsonl")
    assert (len(nums), len(sources), len(claims)) == (1024, 256, 128)
    result = {}
    result["chat"], train = evaluate(nums, "chat", "chat_checked")
    result["plain"], _ = evaluate(nums, "name", "checked")
    result["no_new_fact"], _ = evaluate(sources, "criterion", "compact")
    for field in ("true", "false"):
        result[field], _ = evaluate(claims, "neutral", field, train)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
