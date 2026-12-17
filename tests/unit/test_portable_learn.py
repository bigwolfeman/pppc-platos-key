"""The packaged state extract must agree with the full study's fixed selection and arithmetic."""

import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

from lab.portable_learn import demo


def test_selection_and_parity():
    base = demo.HERE.parent / "experiments/results/2026-12-17-return-trained-switch"
    demo.check(demo.DATA)
    meta = json.loads((demo.DATA / "manifest.json").read_text())
    ix = meta["practice_indices"]
    assert ix == json.loads((base / "log.json").read_text())[0]["uniform.16"]["indices"]
    np.testing.assert_array_equal(
        np.load(demo.DATA / "receipts.npz")["ticks"], np.load(base / "feedback.npz")["observations"][ix, :2]
    )
    v = np.load(demo.DATA / "prior.npz")
    w = np.vstack([v["gate"], v["values"]])
    new, count = demo.fit(demo.states(demo.DATA / "practice.npz"), demo.costs(demo.DATA / "receipts.npz", True)[0], w)
    assert count == 9
    np.testing.assert_array_equal(new[1:], w[1:])
    np.testing.assert_allclose(new[0], np.load(base / "uniform16.npz")["gates"][0], atol=1.0e-7)
    pred = demo.read(new, demo.states(demo.DATA / "audit.npz"))
    np.testing.assert_allclose(pred, np.load(base / "scores.npz")["uniform.16.sign"][:16, :2].ravel(), atol=1.0e-7)


def test_empty_and_invalid():
    x = np.ones((3, 4096))
    w = np.zeros((3, 4097))
    w[0, -1] = 1
    new, n = demo.fit(x, np.ones((3, 2)), w)
    assert n == 0
    np.testing.assert_array_equal(new, w)
    with pytest.raises(ValueError):
        demo.fit(x, np.ones((3, 1)), w)
    with pytest.raises(ValueError):
        demo.read(w, np.full((1, 4096), np.nan))


def test_corrupt(tmp_path):
    d = tmp_path / "data"
    shutil.copytree(demo.DATA, d)
    (d / "audit.npz").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="changed"):
        demo.check(d)


def test_minimal_distribution(tmp_path):
    kit = tmp_path / "lab"
    shutil.copytree(demo.HERE, kit / "portable_learn", ignore=shutil.ignore_patterns("__pycache__"))
    ref = kit / "portable_route"
    ref.mkdir()
    for name in ("__init__.py", "workload.py"):
        shutil.copy(demo.HERE.parent / "portable_route" / name, ref / name)
    t = subprocess.run(
        [sys.executable, "-m", "lab.portable_learn.demo", "--recorded"],
        env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Sealed reference reproduced" in t.stdout and "optimal 20/32 -> 26/32" in t.stdout
