import json
from pathlib import Path

import numpy as np

from lab.bias_stream import core, score
from lab.decision_replay.scorer import digest

D = Path(__file__).resolve().parents[2] / "lab/experiments/results/2026-12-17-one-bit-intercept"


def test_recorded_streams():
    r = json.loads((D / "result.json").read_text())
    v = np.load(D / "counts.npz")
    t = json.loads((D / "receipts/trial-grade.json").read_text())
    assert t["result"]["digest"] == digest(r)
    assert (
        digest(json.loads((D / "receipts/trial-predict.json").read_text()))
        == t["previous"]
        == (D / "predict.sha").read_text().strip()
    )
    for i, name in enumerate(core.NAMES):
        assert np.all(v["charges"][:, i] == core.CHARGE[name] * 616)
        for k, section in enumerate(score.STRATA):
            sl = slice(4 * k, 4 * k + 4)
            for j, p in enumerate(core.PREFIXES):
                counts = r["results"][section][str(p)]["counts"][name]
                assert all(v[a][:, j, i, sl].sum() == counts[a] for a in ("held", "served"))
    for k, section in enumerate(score.STRATA):
        sl = slice(4 * k, 4 * k + 4)
        delta = v["switch_wins"][:, -1, sl].astype(int) - v["switch_loss"][:, -1, sl]
        assert np.array_equal(delta, v["held"][:, -1, 1, sl].astype(int) - v["held"][:, -1, 0, sl])
        ci = np.quantile(np.random.default_rng(0).choice(delta.mean(1) / 616, (10000, 32)).mean(1), [0.025, 0.975])
        np.testing.assert_allclose(ci, r["results"][section]["616"]["effects"]["eps1_zero-eps1"]["ci"])
