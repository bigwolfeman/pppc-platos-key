"""Offline replay of saved decision and budget receipts. No parent, benchmark or GPU."""

import hashlib
import json
import runpy
from pathlib import Path

import numpy as np

from lab.decision_replay.scorer import digest
from lab.return_gate import stats

LAB = Path(__file__).resolve().parents[2] / "lab"
RES = LAB / "experiments/results"
A = RES / "2026-12-17-return-trained-switch"
B = RES / "2026-12-17-one-observed-plan"
C = LAB / "spikes/return-admission"


def read(p):
    return json.loads(p.read_text())


def load(p):
    with np.load(p, allow_pickle=False) as f:
        return dict(f)


def test_chains_and_replay():
    for i, (h, p) in enumerate(zip((A / "both.sha").read_text().splitlines(), (A, B), strict=True)):
        prev = None
        for key in (["mask"] if i else []) + ["fit", "predict", "grade"]:
            rec = read(p / "receipts" / f"trial-{key}.json")
            assert rec["previous"] == prev
            prev = digest(rec)
            for k, sha in rec["files"].items():
                if (p / k).exists():
                    assert hashlib.sha256((p / k).read_bytes()).hexdigest() == sha
            if key == "predict":
                assert prev == h
    scores = load(A / "scores.npz")
    cost = load(A / "cost.npz")["observations"][:, :, :2]
    assert stats.compare(scores, cost, read(A / "log.json")) == read(A / "result.json")


def test_blinded_policy():
    logs = load(B / "log.npz")["rows"]
    given = load(A / "feedback.npz")["observations"]
    assert logs.shape == (1536, 6)
    np.testing.assert_array_equal(logs[:, 2], given[np.arange(1536), logs[:, 1].astype(int)])
    assert np.all(logs[:, 5] == 0.5)
    s = load(B / "scores.npz")
    r = read(B / "result.json")
    c = load(A / "cost.npz")["observations"][:, :, :2]
    base = c.min(2)
    prior = load(A / "scores.npz")["frozen"]
    train = read(A / "log.json")
    for k, summary in r.items():
        indices = np.concatenate([np.array(t[f"uniform.{k}"]["indices"]) + 48 * i for i, t in enumerate(train)])
        assert logs[indices, 2].sum() == summary["spent"]
        for j, w in enumerate(("trained", "transfer", "prior")):
            a = np.arange(2 * j, 2 * j + 2)
            old = np.where(prior[:, a] > 0, c[:, :, 1], c[:, :, 0])
            pred = s["center." + k][:, a] > 0
            v = np.where(pred, c[:, :, 1], c[:, :, 0])
            assert (v == base).sum() == summary[w]["scores"]["center"]["optimal"]
            d = ((old - v) / base).reshape(32, 32).mean(1)
            np.testing.assert_allclose(
                np.percentile(np.random.default_rng(0).choice(d, (10000, 32)).mean(1), [2.5, 97.5]),
                summary[w]["effects"]["frozen"]["ci"],
                atol=1e-12,
            )


def test_admission_replay():
    assert runpy.run_path(str(C / "check.py"))["evaluate"](load(C / "choices.npz")) == read(C / "result.json")
