"""Independent single-record arithmetic check on the archived triage spike."""

from __future__ import annotations

import json
import runpy
from collections import defaultdict
from math import exp, fsum, log
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
P = ROOT / "lab/spikes/revision-audit"
checks = runpy.run_path(str(P / "check.py"))


def test_tallies_and_choice_alignment():
    report = checks["inspect"]()
    assert report == json.loads((P / "result.json").read_text())
    assert report["scope"]["true"]["total_errors"] == 576 - 255 - 203
    assert report["self_cue"]["true"]["total_errors"] == 1152 - 481 - 469
    assert report["conflicting"]["wrong_when_larger"] == 0


def soft(z):
    u = [exp(t - max(z)) for t in z]
    return [v / sum(u) for v in u]


def choose(z):
    return max(range(3), key=z.__getitem__)


@pytest.mark.parametrize("label,k,z", [("chat", "chat", "chat_checked"), ("plain", "name", "checked")])
def test_independent_rank(label, k, z):
    groups = defaultdict(list)
    for row in map(
        json.loads,
        (ROOT / "lab/experiments/results/2026-12-11-local-reference-transfer/future/rows.jsonl")
        .read_text()
        .splitlines(),
    ):
        if row["group"] != "primary":
            continue
        a = row["logits"][k]
        b = row["logits"][z]
        p, q = soft(a), soft(b)
        j = choose(a)
        g = row["gold"]
        h = choose(b)
        value = fsum(u * log(2 * u / (v + w)) for v, w in zip(p, q, strict=True) for u in (v, w)) / 2
        groups[row["family"]].append(
            (
                row["index"],
                {"revision": value, "drop": p[j] - q[j], "first_change": int(j != h), "margin": sorted(a)[-2] - max(a)},
                (j != g, j != g and h == g, j == g and h != g),
            )
        )
    assert len(groups) == 128
    data = checks["inspect"]()["selection"][label + "_to_" + label]
    for method in ["revision", "drop", "first_change", "margin"]:
        outcomes = [max(sorted(v), key=lambda t: t[1][method])[2] for v in groups.values()]
        assert data[method] == list(map(sum, zip(*outcomes, strict=True)))
