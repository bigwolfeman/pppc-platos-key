"""Scalar checks of the archival spike and domain split, not an unseen model test."""

from __future__ import annotations

import json
import runpy
from collections import defaultdict
from math import exp, fsum, log
from pathlib import Path

import numpy as np
import pytest

DIR = Path(__file__).parents[2] / "lab/spikes/weakness-classifier"
module = runpy.run_path(str(DIR / "check.py"))


def test_wrong_is_not_the_same_as_fixable():
    a = np.array([[0, 1, 0], [0, 1, 0], [1, 0, 0], [1, 0, 0]], float)
    b = np.array([[0, 0, 2], [0, 0, 2], [0, 0, 2], [4, 0, 0]], float)
    old, new, signals, _ = module["features"](a, b)
    y = np.array([2, 0, 0, 0])
    regret = (new == y).astype(int) - (old == y).astype(int)
    assert regret.tolist() == [1, 0, -1, 0]
    assert signals[0, 0] == pytest.approx(-log(exp(1) / (exp(1) + 2)))
    assert signals[0, 1] == pytest.approx(exp(1) / (exp(1) + 2) - 1 / (exp(2) + 2))
    assert signals[-1, 1] < 0
    assert np.allclose(signals[:3], signals[0])


def test_train_only_on_other_domains():
    x = np.array([[1, 2, 1], [1, 3, 0], [1, 1, 1], [4, 2, 1], [1, 1, 0], [2, 1, 1]], float)
    d = np.array(["A"] * 3 + ["B"] * 3)
    y = np.array([1, 0, 1, 0, 1, 0])
    r = np.array([1, 0, 0, -1, 0, -1])
    first = module["crossfit"](x, y, r, d)
    y[:3] = 1 - y[:3]
    r[:3] *= -1
    second = module["crossfit"](x, y, r, d)
    for a, b in zip(first, second, strict=True):
        assert np.array_equal(a[:3], b[:3])
    with pytest.raises(ValueError):
        module["crossfit"](x, y, r, np.array(["A"] * 6))


def original_probability(z, which):
    return exp(z[which] - max(z)) / fsum(exp(v - max(z)) for v in z)


@pytest.mark.parametrize(
    "setting,before,after",
    [("chat", "chat", "chat_checked"), ("plain", "name", "checked"), ("no_new_fact", "criterion", "compact")],
)
def test_scalar_reconstruction(setting, before, after):
    report = json.loads((DIR / "result.json").read_text())[setting]
    if setting == "no_new_fact":
        rows = module["rows"]("2026-12-11-authority-follows-evidence/registered/rows.jsonl", "view", "semantic")
    else:
        rows = module["rows"]("2026-12-11-local-reference-transfer/future/rows.jsonl", "group", "primary")
    groups = defaultdict(list)
    for row in rows:
        a, b = (row["logits"][k] for k in (before, after))
        p = a.index(max(a))
        q = b.index(max(b))
        g = row["gold"]
        orig = original_probability(a, p)
        post = original_probability(b, p)
        groups[row["family"]].append(
            ({"S": -log(orig), "D": orig - post, "first_change": p != q}, p != g, int(q == g) - int(p == g))
        )
    for k in ("S", "D", "first_change"):
        sel = [max(v, key=lambda r: r[0][k]) for v in groups.values()]
        assert (sum(v[1] for v in sel), sum(v[2] > 0 for v in sel), sum(v[2] < 0 for v in sel)) == tuple(
            report["one"][k][f] for f in ("errors", "fix", "harm")
        )
    assert sum(v[2] for group in groups.values() for v in group) == report["all_r"]["net"]
