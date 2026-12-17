"""Offline cross-checks: same tasks and costs in both reports, full receipt chains."""

import hashlib
import json
from pathlib import Path

import numpy as np

from lab.decision_replay.scorer import digest
from lab.meta_gate import run
from lab.scope_grid import grid

R = Path(__file__).resolve().parents[2] / "lab/experiments/results"
A = R / "2026-12-17-crossed-scope"
B = R / "2026-12-17-policy-value-gate"


def read(path):
    return json.loads(path.read_text())


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def test_scope_seal():
    for p, h in zip((A, B), (A / "both.sha").read_text().splitlines(), strict=True):
        prev = None
        for name in ("fit", "predict", "grade"):
            t = read(p / "receipts" / f"trial-{name}.json")
            assert t["previous"] == prev
            prev = digest(t)
            if name == "predict":
                assert prev == h
            for k, v in t["files"].items():
                if (p / k).exists():
                    assert hashlib.sha256((p / k).read_bytes()).hexdigest() == v


def test_scope_reports():
    z = load(A / "scores.npz")
    h = load(B / "scores.npz")
    flags = load(A / "flags.npz")
    obs = load(A / "cost.npz")["observations"][:, :, :2]
    assert obs.shape == (384, 2, 2)
    assert grid.report(z, flags, obs) == read(A / "result.json")
    assert run.report(h, obs) == read(B / "result.json")
    np.testing.assert_array_equal(h["domain"] > 0, z["support"] > 0)
    np.testing.assert_array_equal(z["support"] > 0, np.where(flags["support"], z["new"], z["old"]) > 0)
