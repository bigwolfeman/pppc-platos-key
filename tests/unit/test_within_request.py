import json
import runpy
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2] / "lab/spikes/within-request"
probe = runpy.run_path(str(ROOT / "check.py"))


def test_directed_odds_and_constant_within_request():
    x = np.log([[[0.99, 0.006, 0.004], [0.50, 0.30, 0.20]], [[0.60, 0.20, 0.20], [0.80, 0.1, 0.1]]])
    y = np.log([[[0.90, 0.05, 0.05], [0.41, 0.31, 0.28]], [[0.60, 0.20, 0.20], [0.80, 0.1, 0.1]]])
    scores = probe["scores"](x, y)
    assert scores["D"][0] == pytest.approx([0.09, 0.09])
    assert scores["dL"][0] == pytest.approx([np.log(11), np.log(0.59 / 0.41)])
    for v in probe["scores"](x + 8, y - 2):
        assert np.allclose(probe["scores"](x + 8, y - 2)[v], scores[v])
    # Original winner is column zero in every presentation; only the first group is mixed.
    s = probe["stats"](x, x, np.array([[0, 1], [0, 0]]))
    assert s["counts"]["mixed"] == 1
    assert s["D"]["within_macro"] == s["D"]["within_weighted"] == 0.5


def test_archive_totals():
    r = probe["run"]()
    assert r["true"]["counts"]["errors"] == 1152 - 481 - 469
    assert r["true"]["counts"]["mixed"] == 100 and r["true"]["counts"]["pairs"] == 724
    assert r["true"]["D"]["within_weighted"] == pytest.approx(723 / 724)
    assert r["false"]["dL"]["within_weighted"] == 0
    assert r["inferred"]["counts"]["all_fixed"] == 161 and r["inferred"]["counts"]["all_broken"] == 109
    ref = json.loads((ROOT / "result.json").read_text())
    for condition, c in r.items():
        for k, v in c.items():
            assert v == pytest.approx(ref[condition][k])
