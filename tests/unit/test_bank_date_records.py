"""Independent aggregate replay of Banking77 adaptations; neither upstream text nor models required."""

import json
from pathlib import Path

import numpy as np

from lab.decision_replay.scorer import digest

ROOT = Path(__file__).resolve().parents[2] / "lab/experiments/results"
A = ROOT / "2026-12-17-public-intent-transfer"
B = ROOT / "2026-12-17-learned-attempt-order"


def read(path):
    return json.loads(path.read_text())


def ci(d):
    x = d.reshape(32, 4).mean(1)
    return np.quantile(np.random.default_rng(0).choice(x, (10000, 32)).mean(1), [0.025, 0.975])


def test_registered_seals():
    for d, h in zip([A, B], (A / "both.sha").read_text().splitlines(), strict=True):
        assert digest(read(d / "receipts/trial-predict.json")) == h == read(d / "receipts/trial-grade.json")["previous"]


def test_public_intent_counts():
    with np.load(A / "counts.npz", allow_pickle=False) as counts:
        for k, t in read(A / "result.json").items():
            for arm, y in t["arms"].items():
                values = counts[f"{k}.{arm}"]
                assert values.shape == (128, 77) and values.sum() == y["ok"]
            for arm, v in t["head_minus"].items():
                diff = counts[k + ".head"].astype(int) - counts[f"{k}.{arm}"]
                wins = int(counts[f"{k}.{arm}.wins"].sum())
                assert wins == v["better"] and wins - diff.sum() == v["worse"]
                np.testing.assert_allclose(ci(diff.sum(1) / 3080), v["ci"], atol=1.0e-12)
                np.testing.assert_allclose(diff.mean(0) / 40, v["per_intent"], atol=1.0e-12)


def test_paid_attempts():
    t = read(B / "result.json")
    with np.load(B / "counts.npz", allow_pickle=False) as v:
        for k in ("guided", "random"):
            assert np.array_equal(v[k].sum((0, 2)), t[k]["correct"])
            assert v[k + "_first"][:, :410].sum() == t[k]["first_ok"]
            n = v[k + "_length"]
            assert n.min() >= 1 and n.max() <= 3 and n.sum() == t[k]["total_calls"]
            assert [int((n.cumsum(1) <= q).sum()) for q in (308, 616, 1232, 2464, 3696)] == t[k]["resolved"]
        for j, k in enumerate([308, 616, 1232, 2464, 3696]):
            diff = v["guided"][:, j].astype(int) - v["random"][:, j]
            effect = t["effects"][str(k)]
            assert v["wins"][:, j].sum() == effect["better"] and diff.sum() == effect["better"] - effect["worse"]
            np.testing.assert_allclose(ci(diff.sum(1) / 3080), effect["ci"], atol=1e-12)
