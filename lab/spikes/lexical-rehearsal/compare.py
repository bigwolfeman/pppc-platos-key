"""PYTHONPATH=. python lab/spikes/lexical-rehearsal/compare.py [fresh root to pack]"""

import json
import sys
from pathlib import Path

import numpy as np

from lab.rehearsal_transfer import audit as a

HERE = Path(__file__).resolve().parent


def hits(folder):
    with np.load(folder / "blocks.npz", allow_pickle=False) as f:
        return [np.unpackbits(f[k], axis=-1).astype(bool) for k in ["hits", "practice"]]


def run():
    if not __debug__:
        raise RuntimeError("assertions required")
    ref = a.REPORT
    if len(sys.argv) > 1:
        a.REPORT = HERE
        a.pack(Path(sys.argv[1]))
        a.REPORT = ref
    text = a.check(HERE)
    q = a.check(ref)
    out = {}
    draws = np.random.default_rng(0).integers(0, 32, (10000, 32))
    h, p = hits(ref)
    v, t = hits(HERE)
    assert np.array_equal(h[:, :, 3:], v[:, :, 3:]) and np.array_equal(p[:, 3:], t[:, 3:])
    for i, k in enumerate(a.SCENES):
        s = slice(4 * i, 4 * i + 4)
        out[k] = {}
        for phase, b, c in [("held", h[:, -1, 2, s], v[:, -1, 2, s]), ("practice", p[:, 2, s], t[:, 2, s])]:
            d = b.astype(int) - c
            g = d.mean((1, 2))
            out[k][phase] = {
                "qwen": int(b.sum()),
                "lexical": int(c.sum()),
                "n": int(d.size),
                "wins": int((d > 0).sum()),
                "losses": int((d < 0).sum()),
                "gap_pp": 100 * g.mean(),
                "ci_pp": np.quantile(100 * g[draws].mean(1), [0.025, 0.975]).tolist(),
            }
            if phase == "held":
                assert (
                    b.sum() == q[k]["1232"]["arms"]["spaced"]["test"]
                    and c.sum() == text[k]["1232"]["arms"]["spaced"]["test"]
                )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    run()
