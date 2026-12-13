"""Recompute the descriptive tallies and realized gains without loading a model or needing the benchmark."""

import json
from math import isclose
from pathlib import Path


def check(rows):
    assert len(rows) == 12 and len({r["case"] for r in rows}) == 12
    for r in rows:
        computed = [int(sum(a) < sum(b)) for a, b in r["logp"]]
        assert computed == r["decisions"]
        assert all(
            isclose(-sum(pair[choice]) / len(pair[choice]), nll)
            for pair, choice, nll in zip(r["logp"], computed, r["nll"], strict=True)
        )
        assert max(range(4), key=r["review_logits"].__getitem__) == r["picks"]["self_review"]
        assert max(range(3), key=r["nll"].__getitem__) + 1 == r["picks"]["surprise"]
        assert min(range(3), key=r["gap"].__getitem__) + 1 == r["picks"]["small_gap"]
        if r["key"] is not None:
            assert max(range(3), key=r["key"].__getitem__) + 1 == r["picks"]["activation"]
    audit = rows[4:]
    print(
        "beneficial edits",
        sum(sum(v > 0 for v in r["profits_if_flipped_minus_actual"]) for r in audit),
        "of",
        3 * len(audit),
    )
    for name in audit[0]["picks"]:
        gains = [([0] + r["profits_if_flipped_minus_actual"])[r["picks"][name]] for r in audit]
        print(
            name,
            "useful",
            sum(g > 0 for g in gains),
            "best",
            sum(g == max(r["profits_if_flipped_minus_actual"]) for r, g in zip(audit, gains, strict=True)),
            "harmful",
            sum(g < 0 for g in gains),
            "total gain",
            sum(gains),
        )


if __name__ == "__main__":
    check(json.loads(Path(__file__).with_name("diagnostic.json").read_text())["rows"])
