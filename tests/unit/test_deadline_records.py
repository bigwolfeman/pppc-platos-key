"""Lightweight audit of all saved calendar decisions independent of any hidden-state archive."""

import json
from pathlib import Path

import numpy as np

from lab.deadline import build, score
from lab.deadline_sparse.method import report
from lab.decision_replay.scorer import digest

ROOT = Path(__file__).resolve().parents[2] / "lab/experiments/results"
A = ROOT / "2026-12-17-local-deadline-conventions"
B = ROOT / "2026-12-17-sparse-deadline-feedback"


def read(p):
    return json.loads(p.read_text())


def test_picks_and_masks():
    data, _ = build.generate(False)
    target = score.verify(data["audit"])
    train = score.verify(data["practice"])
    r = read(A / "result.json")
    s = read(B / "result.json")
    ledger = read(B / "ledger.json")
    with np.load(A / "picks.npz") as v, np.load(B / "picks.npz") as w, np.load(B / "masks.npz") as masks:
        for k in v.files:
            assert (v[k] == target.argmax(2)).sum() == r["arms"][k]["ok"]
        for k, m in masks.items():
            assert (m != -1).sum() == ledger[k]["paid"]
            np.testing.assert_array_equal(m[m >= 0], train[m >= 0])
            assert np.all((m != -1).sum((1, 2)) <= int(k.split(".")[0]))
        for k in ("semantic", "lexical"):
            np.testing.assert_array_equal(v[k], w["384.breadth." + k])
            np.testing.assert_array_equal(v[k], w["384.economical." + k])
        assert report({k: np.eye(4)[v] for k, v in w.items()}, target.argmax(2)) == s
    for p, h in zip((A, B), (A / "both.sha").read_text().splitlines(), strict=True):
        assert digest(read(p / "receipts/trial-predict.json")) == h == read(p / "receipts/trial-grade.json")["previous"]
