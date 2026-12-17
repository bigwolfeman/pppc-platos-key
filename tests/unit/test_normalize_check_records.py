"""Recompute the registered two contrasts from saved stream counts, without fitting a learner."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "lab/experiments/results/2026-12-17-normalize-check-trial"


def test_independent_trial_receipts():
    gates = json.loads((ROOT / "gates.json").read_text())
    assert len(gates["per_stream"]) == 64 and all(gates["all"].values())
    records = [json.loads(line) for line in (ROOT / "per_stream.jsonl").read_text().splitlines()]
    assert all(r["B"] == r["receipts"] for r in records)
    sample = {(r["arm"], r["stream"]): r for r in records if r["regime"] == "novel" and r["B"] == 512}

    def column(arm, k):
        return np.array([sample[arm, i][k] for i in range(32)])

    a = column("decomposed", "ok")
    assert (
        a.sum() == 10407 and column("decomposed", "af_ok").sum() == 1040 and column("decomposed", "af_n").sum() == 1636
    )
    for control, total, interval in [
        ("gate_only", 9496, [0.06519, 0.08325]),
        ("null_decomposed", 7100, [0.24568, 0.29167]),
    ]:
        b = column(control, "ok")
        assert b.sum() == total
        d = (a - b) / 384
        assert np.all(d > 0)
        np.testing.assert_allclose(
            np.quantile(np.random.default_rng(0).choice(d, (10000, 32)).mean(1), [0.025, 0.975]), interval, atol=1e-5
        )
