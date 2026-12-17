"""Closed-data rate sensitivity. See NOTES.md. No request text or individual decision export."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from lab.bias_stream import core, score
from lab.decision_replay.scorer import digest

RATES = {"none": 0, "tiny": 1 / 256, "slow": 1 / 64, "medium": 1 / 16, "quarter": 0.25, "full": 1, "decay": None}


def simulate(x, test, y, u, gamma):
    norm = core.OnlineNormalizer(x.shape[1])
    w = np.zeros((x.shape[1], 16, 4), "f")
    bias = np.zeros((16, 4), "f")
    hist = []
    for j, raw in enumerate(x):
        v = norm.step(raw)
        z = ((v @ w.reshape(len(v), -1)).reshape(16, 4) + bias).astype("d")
        a = core._act("eps", z, *u[j, :2])
        hist.append(a)
        bit = (y[:, j] == a) ^ (u[j, 2] < core.NOISE)
        g = core._grad("fail", z, a, bit.astype("d"), None).astype("f")
        w -= v[:, None, None] * g
        bias -= np.float32(gamma if gamma is not None else (j + 1) ** -0.5) * g
    pred = (norm.transform(test) @ w.reshape(len(v), -1)).reshape(len(test), 16, 4) + bias
    return np.stack(hist, axis=1), pred.argmax(2).T


def run(p):
    v = p / "trial"
    q = p / "gpujob/farm_voice/capture"
    ref = Path(__file__).resolve().parents[2] / "experiments/results/2026-12-17-one-bit-intercept"
    read = lambda f: json.loads(f.read_text())
    seal = read(ref / "capture-seal.json")
    lock = read(ref.parents[2] / "bias_stream/lock.json")["capture"]

    def verify(f, h):
        assert hashlib.sha256(f.read_bytes()).hexdigest() == h

    def bank(k):
        f = q / (k + ".pt")
        verify(f, seal["files"][f.name])
        items = read(v / (k + ".json"))
        assert digest(items) == lock["hashes"][k]
        return torch.load(f, weights_only=True, map_location="cpu").float().numpy(), items

    x, train = bank("practice")
    z, test = bank("audit")
    verify(v / "predict/picks.npz", read(ref / "receipts/trial-predict.json")["files"]["picks.npz"])
    picks = np.load(v / "predict/picks.npz")["y"]
    fh = read(ref / "receipts/trial-fit.json")["files"]
    result = {k: [] for k in RATES}
    for i in range(32):
        perm, u = score.schedule(i, len(x))
        y = score.labels(train, i, False)[:, perm]
        t = score.labels(test, i, False)
        f = v / f"fit/ledger{i}.npz"
        verify(f, fh[f.name])
        old = np.load(f)["actions"]
        for k, g in RATES.items():
            acts, pred = simulate(x[perm], z, y, u, g)
            if g in (0, 1):
                j = 1 - int(g)
                np.testing.assert_array_equal(old[j], acts)
                np.testing.assert_array_equal(picks[i, -1, j], pred)
            cells = []
            for l in range(0, 16, 4):
                s = slice(l, l + 4)
                mode = np.arange(4)[:, None]
                hit = pred[s] == t[s]
                modal = t[s] == mode
                cells.append(
                    [
                        int((acts[s] == y[s]).sum()),
                        int(hit.sum()),
                        int((hit & modal).sum()),
                        int((hit & ~modal).sum()),
                        int(modal.sum()),
                        int((pred[s] == mode).sum()),
                    ]
                )
            result[k].append(cells)
        if i % 8 == 7:
            print("validated", i + 1, flush=True)
    return result


if __name__ == "__main__":
    result = run(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result, separators=(",", ":")) + "\n")
    for k, a in result.items():
        m = np.array(a).sum(0)
        print(k, "served,final", m[:, :2].tolist(), "skew majority and rare", m[2, 2:].tolist())
