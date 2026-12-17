import json
from pathlib import Path

import numpy as np


def test_all_blocks_and_endpoints():
    lab = Path(__file__).resolve().parents[2] / "lab"
    raw = json.loads((lab / "spikes/slow-prior/result.json").read_text())
    prev = np.load(lab / "experiments/results/2026-12-17-one-bit-intercept/counts.npz")
    assert len(raw) == 7
    for k, v in raw.items():
        a = np.array(v)
        assert a.shape == (32, 4, 6)
        np.testing.assert_array_equal(a[:, :, 1], a[:, :, 2] + a[:, :, 3])
        assert (a[:, 2:, 4] == 1600).all()
        if k in ("none", "full"):
            for i, when in enumerate(("served", "held")):
                np.testing.assert_array_equal(a[:, :, i], prev[when][:, -1, int(k == "none")].reshape(32, 4, 4).sum(-1))
