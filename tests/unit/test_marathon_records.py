"""Replay both pairs of sealed forecasts without CUDA, a tokenizer, a database or the old source banks."""

import json
from pathlib import Path

import numpy as np

from lab.blind_bridge.run import report
from lab.decision_replay.scorer import digest
from lab.format_bridge import analysis
from lab.query_patch import patch
from lab.query_voice import score

ROOT = Path(__file__).resolve().parents[2] / "lab/experiments/results"


def path(name):
    return ROOT / ("2026-12-16-" + name)


def read(p):
    return json.loads(p.read_text())


def load(p):
    with np.load(p, allow_pickle=False) as fp:
        return dict(fp)


def check(p, q):
    seals = (p / "both.sha").read_text().splitlines()
    assert len(seals) == 2
    for base, h in zip((p, q), seals, strict=True):
        rec = base / "receipts"
        assert digest(read(rec / "trial-predict.json")) == h == read(rec / "trial-grade.json")["previous"]
        assert read(rec / "trial-predict.json")["previous"] == digest(read(rec / "trial-fit.json"))
    return load(p / "cost.npz")["observations"][:, :2]


def test_paired_and_patch_decisions():
    p, q = map(path, ("sqlite-conditional-reader", "single-pass-plan-patch"))
    cost = check(p, q)
    assert cost.shape == (1536, 2)
    for style in ("standard", "changed"):
        primary = load(p / f"{style}.npz")
        adjusted = load(q / f"{style}.npz")
        dot = load(q / f"{style}_direct.npz")
        np.testing.assert_array_equal(primary["first"], adjusted["native"])
        assert score.evaluate(cost, primary) == read(p / "result.json")[style]
        assert patch.summary(cost, adjusted, dot) == read(q / "result.json")[style]


def test_style_decisions():
    p, q = map(path, ("format-calibration", "unknown-format-selection"))
    cost = check(p, q)
    assert cost.shape == (512, 2)
    x = load(p / "scores.npz")
    y = load(q / "scores.npz")
    assert analysis.report(x, cost) == read(p / "result.json")
    assert report(y, cost) == read(q / "result.json")
    np.testing.assert_array_equal(x["affine"][2:] > 0, y["known"] > 0)
