import runpy
from pathlib import Path

import numpy as np
import torch

from lab.delayed_rule.run import make, model


def test_reduced_recurrence_exact(monkeypatch):
    p = Path(__file__).resolve().parents[2] / "lab/spikes/recurrent-rule-axis"
    monkeypatch.syspath_prepend(str(p))
    mod = runpy.run_path(str(p / "check.py"))
    t = make(7, 4, 4)
    h, mask, a, b, _ = t
    for s in range(3):
        net = model.init(s)
        z = mod["encode"](net, t)
        gap = mod["margins"](net, z, a, b)
        assert z.shape == (len(h), 2)
        torch.testing.assert_close(
            gap, model.score(net, h, mask, b) - model.score(net, h, mask, a), rtol=1e-10, atol=1e-12
        )


def test_recorded_interventions(monkeypatch):
    import json

    p = Path(__file__).resolve().parents[2] / "lab/spikes/recurrent-rule-axis"
    monkeypatch.syspath_prepend(str(p))
    mod = runpy.run_path(str(p / "phase.py"))
    r = mod["analyze"]()
    saved = json.loads((p / "phase.json").read_text())
    for seed, x in r.items():
        for k in ("normal", "exchange_sign", "exchange_magnitude", "reflect"):
            assert x[k] == saved[seed][k]
        np.testing.assert_allclose(x["perp"], saved[seed]["perp"], atol=1e-10)
