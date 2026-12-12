"""Second implementation of the locked contrasts. Run from repo root; see lab/local_reference/PROTOCOL.md."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np


def read(path):
    return json.loads(path.read_text())


def rows(path):
    groups = defaultdict(list)
    for line in (path / "rows.jsonl").read_text().splitlines():
        row = json.loads(line)
        groups[row["family"]].append(row)
    return groups


def winner(scores):
    return max(range(3), key=scores.__getitem__)


def adjust(x, base):
    return [u - v for u, v in zip(x, base, strict=True)]


def compare(left, right):
    return [int(a) - int(b) for a, b in zip(left, right, strict=True)]


def verify(root):
    from lab.invariance.run import locked_prior
    from lab.local_reference.world import family_set

    defs = family_set(False)
    memory = read(root / "history/memory.json")
    past = rows(root / "history")
    future = rows(root / "future")
    digest = hashlib.sha256(json.dumps(memory, sort_keys=True, allow_nan=False).encode()).hexdigest()
    assert digest == read(root / "future/manifest.json")["memory"] == read(root / "history/result.json")["memory"]
    assert sorted(defs) == sorted(future) == sorted(past) and len(past) == 128
    r = read(root / "future/result.json")["results"]["outcome"]
    by_freq = defaultdict(Counter)
    score = defaultdict(list)
    ties = Counter()
    base = locked_prior()["bias"]
    mean_scores = {}
    for key in sorted(past):
        assert len(past[key]) == 4 and all("gold" not in row for row in past[key])
        for mode in ("name", "chat"):
            triple = [mean(row["logits"][mode][j] for row in past[key]) for j in range(3)]
            assert memory["means"][mode][key] == triple
            if mode == "name":
                mean_scores[key] = triple
    for k in sorted(future):
        d, rule = defs[k]
        peers = [a for a in sorted(defs) if defs[a][0] == d]
        other = peers[peers.index(k) - 1]
        destination = random.Random(repr((0, "local_reference", k, "route"))).sample(range(3), 3)

        def truth(x, rule=rule, destination=destination):
            v = rule.check(x)
            return destination[0 if v < rule.low else 1 if v <= rule.high else 2]

        history = Counter(truth(row["x"]) for row in past[k])
        subset = [q for q in future[k] if q["group"] == "primary"]
        assert len(subset) == 8
        for q in subset:
            gold = truth(q["x"])
            assert gold == q["gold"]
            raw = q["logits"]["name"]
            z = adjust(raw, mean_scores[k])
            order = q["order"]
            letters = q["logits"]["letter"]
            choices = {
                "raw": winner(raw),
                "local": winner(z),
                "other": winner(adjust(raw, mean_scores[other])),
                "letter": order[winner(letters)],
                "letter_corrected": order[winner(adjust(letters, base))],
            }
            for label, a in choices.items():
                score[label].append(a == gold)
            a = choices["raw"] == gold
            b = choices["local"] == gold
            by_freq[history[gold]].update(
                n=1, raw=int(a), local=int(b), fixed=int(b and not a), broken=int(a and not b)
            )
            if raw.count(max(raw)) == z.count(max(z)) == 1:
                ties.update(n=1, raw=int(a), local=int(b))
    for left, right, reported in [
        ("local", "raw", r["primary"]),
        ("local", "other", r["secondary"]["local_vs_other"]),
        ("letter_corrected", "letter", r["secondary"]["letter_corrected_vs_letter"]),
    ]:
        change = compare(score[left], score[right])
        counts = (sum(score[left]), sum(score[right]), change.count(1), change.count(-1))
        assert counts == tuple(reported[k] for k in ["correct", "base", "fixed", "broken"])
        diff = np.array(change).reshape(128, 8).mean(1)
        boot = np.random.default_rng(0).choice(diff, size=(10000, 128)).mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        assert np.allclose([diff.mean(), lo, hi], [reported["ci"][k] for k in ("mean", "lo", "hi")], atol=1e-13, rtol=0)
        print(left, right, counts, round(diff.mean(), 6), lo, hi)
    return {"exposure_counts": dict(by_freq), "no_top_ties": ties}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    print(json.dumps(verify(parser.parse_args().root), indent=2, sort_keys=True))
