"""See NOTES.md. Pure NumPy replay of prior Qwen 9B logits, without any model calls."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from platokey.stats import paired_diff

ROOT = Path(__file__).resolve().parents[2] / "experiments/results"


def prob(z):
    x = np.exp(z - z.max(-1, keepdims=True))
    return x / x.sum(-1, keepdims=True)


def js(a, b):
    p, q = prob(a), prob(b)
    m = (p + q) / 2
    return (p * np.log(p / m) + q * np.log(q / m)).sum(-1) / 2


def logits(rows, mode):
    return np.asarray([row["logits"][mode] for row in rows])


def drop(a, b):
    original = a.argmax(-1)[..., None]
    return np.take_along_axis(prob(a) - prob(b), original, axis=-1)[..., 0]


def methods(a, b):
    p = prob(a)
    ordered = np.sort(a, axis=-1)
    changed = a.argmax(-1) != b.argmax(-1)
    values = {
        "revision": js(a, b),
        "drop": drop(a, b),
        "first_change": changed.astype(float),
        "changed_then_js": changed.astype(float) + js(a, b),
        "margin": ordered[:, :, -2] - ordered[:, :, -1],
        "entropy": -(p * np.log(p)).sum(-1),
    }
    masks = {k: np.eye(a.shape[1])[v.argmax(1)] for k, v in values.items()}
    masks["first"] = np.broadcast_to(np.eye(a.shape[1])[0], a.shape[:2])
    masks["random"] = np.ones(a.shape[:2]) / a.shape[1]
    m = changed.copy()
    m[~m.any(1)] = True
    masks["disagreement"] = m / m.sum(1, keepdims=True)
    return masks


def compare(rows):
    gold = np.array([r["gold"] for r in rows]).reshape(-1, 8)
    result = {}
    views = {"chat": ("chat", "chat_checked"), "plain": ("name", "checked")}
    for label, (ka, kb) in views.items():
        a, b = (logits(rows, k).reshape(-1, 8, 3) for k in (ka, kb))
        policies = methods(a, b)
        for target, (ta, tb) in views.items():
            x, y = (logits(rows, k).reshape(-1, 8, 3) for k in (ta, tb))
            wrong = x.argmax(2) != gold
            fixed = wrong & (y.argmax(2) == gold)
            broken = ~wrong & (y.argmax(2) != gold)
            c = {}
            hits = {}
            for name, mask in policies.items():
                counts = [(mask * u).sum(1) for u in (wrong, fixed, broken)]
                hits[name] = counts[0]
                c[name] = [round(float(v.sum()), 3) for v in counts]
            c["differences"] = {k: paired_diff(hits["revision"], hits[k]) for k in ("margin", "disagreement", "random")}
            c["drop_vs_margin"] = paired_diff(hits["drop"], hits["margin"])
            c["unchanged_top_js"] = int((policies["revision"] * (a.argmax(2) == b.argmax(2))).sum())
            c["unchanged_top_js_strengthen"] = int(
                (policies["revision"] * (a.argmax(2) == b.argmax(2)) * (drop(a, b) < 0)).sum()
            )
            c["available"] = int(wrong.any(1).sum())
            c["n"] = len(gold)
            result[label + "_to_" + target] = c
    return result


def conflicting(rows):
    a = logits(rows, "neutral")
    truth = np.array([r["gold"] for r in rows])
    wrong = a.argmax(1) != truth
    out = {}
    for kind in ("true", "false", "true_span", "false_span", "true_tail", "false_tail"):
        b = logits(rows, kind)
        v = js(a, b)
        change = a.argmax(1) != b.argmax(1)
        correct = b.argmax(1) == truth
        out[kind] = {
            "median_js": float(np.median(v)),
            "changed": int(change.sum()),
            "fixed": int((correct & wrong).sum()),
            "broken": int((~correct & ~wrong).sum()),
        }
    out["conflict_drop_larger"] = int((drop(a, logits(rows, "false")) > drop(a, logits(rows, "true"))).sum())
    out["wrong_when_larger"] = int(((drop(a, logits(rows, "false")) > drop(a, logits(rows, "true"))) & wrong).sum())
    return out


def transfer(name):
    p = ROOT / ("2026-12-11-" + name) / "rows.jsonl"
    rows = sorted(
        map(json.loads, p.read_text().splitlines()), key=lambda r: (r["family"], r["binding"], r["scope"], r["order"])
    )
    assert len(rows) in (576, 1152)
    a = logits(rows, "base").reshape(-1, 24, 3)
    gold = np.asarray([r["order"].index(r["gold"]) for r in rows]).reshape(-1, 24)
    old = a.argmax(2) != gold
    variants = (
        {"true": "text", "opposite": "opposite"}
        if name == "latent-scope-transfer"
        else {"true": None, "inferred": "inferred_scope", "neutral": "neutral"}
    )
    out = {}
    for label, signal in variants.items():

        def get(r, signal=signal):
            if signal in (None, "inferred_scope"):
                return r["logits"][("default_text", "exception_text")[r[signal or "scope"]]]
            return r["logits"][signal]

        b = np.array([get(r) for r in rows]).reshape(a.shape)

        def summarize(mask, b=b):
            return [
                round(float((mask * flag).sum()), 3)
                for flag in [old, old & (b.argmax(2) == gold), ~old & (b.argmax(2) != gold)]
            ]

        out[label] = {
            "families": len(a),
            "with_error": int(old.any(1).sum()),
            "total_errors": int(old.sum()),
            **{m: summarize(mask) for m, mask in methods(a, b).items()},
        }
    return out


def inspect():
    p = ROOT / "2026-12-11-local-reference-transfer/future/rows.jsonl"
    rows = sorted(
        [r for r in map(json.loads, p.read_text().splitlines()) if r["group"] == "primary"],
        key=lambda r: (r["family"], r["index"]),
    )
    assert len(rows) == 1024 and len({r["family"] for r in rows}) == 128
    for i in range(0, len(rows), 8):
        assert [r["index"] for r in rows[i : i + 8]] == list(range(8)) and rows[i]["family"] == rows[i + 7]["family"]
    q = ROOT / "2026-12-11-reasons-across-actions/registered/latent.jsonl"
    other = list(map(json.loads, q.read_text().splitlines()))
    assert len(other) == 128
    return {
        "selection": compare(rows),
        "conflicting": conflicting(other),
        "scope": transfer("latent-scope-transfer"),
        "self_cue": transfer("self-cued-rule-application"),
    }


if __name__ == "__main__":
    print(json.dumps(inspect(), indent=2, allow_nan=False))
