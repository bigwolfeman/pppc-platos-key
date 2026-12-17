import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
import pytest

D = Path(__file__).resolve().parents[2] / "lab/spikes/public-weight-replay"
read = runpy.run_path(str(D / "reader.py"))["read"]


@pytest.mark.parametrize("name", ["head", "raw"])
def test_portable_read(name):
    digest = json.loads((D / "result.json").read_text())[name]["digest"]
    p = D / (name + ".npz")
    assert hashlib.sha256(p.read_bytes()).hexdigest() == digest
    with np.load(p, allow_pickle=False) as f:
        w = dict(f)
    assert set(w) == {"weight", "center", "bias"}
    assert all(v.dtype == np.float32 for v in w.values())
    np.testing.assert_array_equal(read(w, w["center"]), w["bias"])
    x = np.random.default_rng(42).normal(size=(8, 4096))
    out = read(w, x)
    np.testing.assert_allclose(out, np.stack([read(w, z) for z in x]), atol=1.0e-5)
    for t in [np.ones(10), np.full(4096, np.nan), np.zeros(4096, dtype=int)]:
        with pytest.raises(ValueError):
            read(w, t)
