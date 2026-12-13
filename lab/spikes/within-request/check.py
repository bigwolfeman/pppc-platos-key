"""Retrospective within-presentation stress check. See NOTES.md."""

import json
from pathlib import Path

import numpy as np

from platokey.stats import auroc

ROOT = Path(__file__).resolve().parents[2] / "experiments/results"


def scores(x, y):
    def probabilities(z):
        v = np.exp(z - z.max(-1, keepdims=True))
        return v / v.sum(-1, keepdims=True)

    w = x.argmax(-1)
    mask = np.eye(x.shape[-1], dtype=bool)[w]

    def odds(z):
        return (z * mask).sum(-1) - np.logaddexp.reduce(np.where(mask, -np.inf, z), axis=-1)

    p, q = probabilities(x), probabilities(y)
    m = (p + q) / 2
    return {
        "S": -np.log(p.max(-1)),
        "D": ((p - q) * mask).sum(-1),
        "dL": odds(x) - odds(y),
        "JS": (p * np.log(p / m) + q * np.log(q / m)).sum(-1) / 2,
        "change": (w != y.argmax(-1)).astype(float),
    }


def stats(x, y, gold):
    err = x.argmax(-1) != gold
    after = y.argmax(-1) != gold
    pos = err[:, :, None] & ~err[:, None, :]
    mixed = pos.any((1, 2))
    count = pos.sum((1, 2))
    idx = np.arange(len(x))
    out = {}
    out["counts"] = {
        "n": len(x),
        "all_correct": int((~err).all(1).sum()),
        "all_wrong": int(err.all(1).sum()),
        "mixed": int(mixed.sum()),
        "errors": int(err.sum()),
        "pairs": int(count.sum()),
        "all_pairs": int(err.sum() * (~err).sum()),
        "all_fixed": int((err & ~after).sum()),
        "all_broken": int((~err & after).sum()),
    }
    for k, v in scores(x, y).items():
        v = np.round(v, 12)  # Equal mathematical scores under column permutations share rank.
        d = v[:, :, None] - v[:, None, :]
        win = ((1.0 * (d > 0) + 0.5 * (d == 0)) * pos).sum((1, 2))
        choice = v.argmax(1)
        out[k] = {
            "pooled": auroc(v[err], v[~err]),
            "within_macro": float((win[mixed] / count[mixed]).mean()),
            "within_weighted": float(win.sum() / count.sum()),
            "errors_picked": int(err[idx, choice].sum()),
            "fix": int((err & ~after)[idx, choice].sum()),
            "harm": int((~err & after)[idx, choice].sum()),
            "top_ties": int(((v == v.max(1, keepdims=True)).sum(1) > 1).sum()),
        }
    return out


def run():
    r = sorted(
        map(json.loads, (ROOT / "2026-12-11-self-cued-rule-application/rows.jsonl").read_text().splitlines()),
        key=lambda t: (t["family"], t["binding"], t["scope"], t["order"]),
    )
    assert len(r) == 1152
    for i in range(0, len(r), 6):
        assert len({(t["family"], t["binding"], t["scope"]) for t in r[i : i + 6]}) == 1
        assert len({tuple(t["order"]) for t in r[i : i + 6]}) == 6
    x = np.array([t["logits"]["base"] for t in r]).reshape(-1, 6, 3)
    g = np.array([t["order"].index(t["gold"]) for t in r]).reshape(-1, 6)
    out = {}
    for k in ["true", "false", "neutral", "inferred"]:

        def arm(t, k=k):
            if k == "neutral":
                return "neutral"
            b = t["inferred_scope"] if k == "inferred" else t["scope"] ^ int(k == "false")
            return ("default_text", "exception_text")[b]

        y = np.asarray([t["logits"][arm(t)] for t in r]).reshape(x.shape)
        out[k] = stats(x, y, g)
    p = ROOT / "2026-12-11-local-reference-transfer/future/rows.jsonl"
    scalar = sorted(
        [t for t in map(json.loads, p.read_text().splitlines()) if t["group"] == "primary"],
        key=lambda t: (t["family"], t["index"]),
    )
    for a, b in [("chat", "chat_checked"), ("name", "checked")]:
        x, y = [np.array([t["logits"][mode] for t in scalar]).reshape(-1, 8, 3) for mode in (a, b)]
        g = np.array([t["gold"] for t in scalar]).reshape(-1, 8)
        out[a + "_different_inputs_same_family"] = stats(x, y, g)
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
