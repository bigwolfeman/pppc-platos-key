"""Run after transfer trial with PYTHONPATH=. and pass its output root; see NOTES.md."""

import json
import sys
from pathlib import Path

import numpy as np

from lab.rehearsal_transfer import audit
from lab.rehearsal_transfer import study as s


def check(x, w):
    diff = w[:, 1:] - w[:, :1]
    assert np.linalg.matrix_rank(diff) == 3
    q = np.linalg.qr(diff, mode="reduced")[0]
    p = x @ q
    y = x - 2 * p @ q.T
    a = x @ w
    b = y @ w
    np.testing.assert_allclose(a[:, 1:] - a[:, :1], b[:, :1] - b[:, 1:], atol=1e-10)
    np.testing.assert_allclose(y[:25] @ y[:25].T, x[:25] @ x[:25].T, atol=1e-10)
    np.testing.assert_allclose(y @ (w - 2 * q @ (q.T @ w)), a, atol=1e-10)
    assert np.array_equal(b.argmax(1), a.argmin(1))
    return a.argmax(1), b.argmax(1), (p * p).sum(1)


def run(root):
    raw = s.features("audit", False)
    labels = []
    before = []
    after = []
    energy = []
    with np.load(audit.REPORT / "forecasts.npz") as f:
        bank = audit.unpack2(f["choices"])[:, -1, 2, :4]
    seal = s.read(audit.REPORT / "receipts/trial-fit.json")["files"]
    for i in range(32):
        name = f"{i}/spaced-1232.npz"
        path = root / "trial/fit" / name
        assert s.sha(path) == seal[name]
        with np.load(path) as f:
            x = raw - f["center"]
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            w = f["weight"].astype(float)
        for j in range(4):
            a, b, e = check(x, w[:, j])
            assert np.array_equal(bank[i, j], a)
            before.extend(a)
            after.extend(b)
            energy.extend(e)
        labels.extend(s.oracle("audit", i, False)[:4])
    t = np.ravel(labels)
    e = np.array(energy)
    cos = 1 - 2 * e
    return {
        "n": t.size,
        "original": int((t == before).sum()),
        "reflected": int((t == after).sum()),
        "changed": int(np.count_nonzero(np.array(before) != after)),
        "energy_mean": float(e.mean()),
        "cosine_p05_median_p95": np.quantile(cos, [0.05, 0.5, 0.95]).tolist(),
        "median_angle_degrees": float(np.median(np.rad2deg(np.arccos(cos)))),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    rng = np.random.default_rng(45)
    check(rng.normal(size=(50, 13)), rng.normal(size=(13, 4)))
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
