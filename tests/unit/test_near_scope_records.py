"""Replay sealed experimental comparisons on CPU without model or external archives."""

import json
from pathlib import Path

import numpy as np

from lab.decision_replay.scorer import digest
from lab.near_scope import method
from lab.paired_route.run import analyze

ROOT = Path(__file__).resolve().parents[2] / "lab/experiments/results"
A = ROOT / "2026-12-16-nearby-semantic-changes"
B = ROOT / "2026-12-17-polarity-bridge"
C = ROOT / "2026-12-17-activation-addressing"


def read(p):
    return json.loads(p.read_text())


def load(p):
    with np.load(p, allow_pickle=False) as x:
        return dict(x)


def test_pregrade_seals():
    for h, folder in zip((A / "both.sha").read_text().splitlines(), (A, C), strict=True):
        r = folder / "receipts"
        assert h == digest(read(r / "trial-predict.json")) == read(r / "trial-grade.json")["previous"]
        assert read(r / "trial-predict.json")["previous"] == digest(read(r / "trial-fit.json"))


def test_replay():
    costs = load(A / "cost.npz")["observations"][:, :, :2]
    assert costs.shape == (512, 2, 2)
    scores = load(A / "scores.npz")
    gate = load(A / "gate.npz")
    assert np.array_equal(gate["accepted"], gate["ratio"] <= 1)
    report, extras = method.grade(costs, gate["accepted"], scores)
    assert report == read(A / "result.json") and extras == read(B / "effects.json")
    assert analyze(load(C / "scores.npz"), load(C / "routes.npz"), costs) == read(C / "result.json")
    assert load(C / "compiled.npz")["values"].shape == (32, 2, 4097)
