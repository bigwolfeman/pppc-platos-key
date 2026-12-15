import numpy as np
import pytest
import torch

from lab.farm_voice import readout as ro
from lab.farm_voice.data import HERE, read
from lab.strong_repair.run import summarize


@pytest.mark.parametrize("dimension", [5, 52])
def test_ridge_exact(dimension):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(12, dimension))
    i, j = rng.integers(12, size=(2, 35))
    y = rng.choice([-1, 1], size=35)
    pairs = np.stack([i, j, y])
    for raw in [True, False]:
        d = x.copy()
        if raw:
            d /= np.std(x[np.r_[i, j]], axis=0)
        v = d[j] - d[i]
        scale = np.sqrt(np.mean((v**2).sum(1)))
        mat = v / scale
        expected = np.linalg.solve(mat.T @ mat + np.eye(dimension), mat.T @ y)
        np.testing.assert_allclose((x[j] - x[i]) @ ro.linear(x, pairs, raw), mat @ expected, atol=1e-9)


def test_checkpoint_is_pointwise(tmp_path):
    rng = np.random.default_rng(0)
    x = {k: rng.normal(size=(30, 11)) for k in (*ro.LINEAR, "engineered")}
    x["rate"] = rng.normal(size=30)
    i, j = rng.integers(30, size=(2, 70))
    pairs = np.stack([i, j, rng.choice([-1, 1], size=70)])
    p = tmp_path / "weights.npz"
    ro.fit(x, pairs, p, 20)
    weights = ro.load(p)
    a = ro.score(x, weights)
    b = ro.score({k: v[:2] for k, v in x.items()}, weights)
    for key in a:
        np.testing.assert_allclose(a[key][:2], b[key], atol=1e-5)
    np.testing.assert_array_equal(a["context"], -a["inverted"])


def test_no_situation_leak_in_crop_control():
    o = {"prompt": "x", "id": "x", "raw": [10, 5, 30, 1, 0, 0, 0], "features": [0] * 17, "prior": 1.0}
    f = [{"options": [o, dict(o, prompt="y", id="y", raw=[10, 5, 30, 5, 20, 1, 2])]}]
    x = ro.design(f, torch.arange(2 * 3 * 2 * 6).view(2, 3, 2, 6).bfloat16())
    assert np.array_equal(*x["crop"]) and not np.array_equal(*x["context"])


def test_earlier_repair_replay():
    p = HERE.parent / "experiments/results/2026-12-15-correcting-a-strong-planner"
    assert summarize(read(p / "rows.json")) == read(p / "result.json")
