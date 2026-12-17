"""Separable intercept and contextual write. Closed-data diagnostic, see NOTES.md."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from lab.bias_stream import core, score
from lab.decision_replay.scorer import digest


def run(x, z, truth, u, scope, scale):
    norm = core.OnlineNormalizer(x.shape[1])
    w = np.zeros((x.shape[1], 16, 4), "f")
    N = np.full((16, 4), 4.0)
    H = np.ones((16, 4))
    j = np.arange(16)
    log = []
    for t, row in enumerate(x):
        h = norm.step(row)
        raw = (h @ w.reshape(len(h), -1)).reshape(16, 4) + scale * np.log(H / N)
        probe = t < 4 or u[t, 0] < 0.1
        a = np.full(16, t) if t < 4 else core._act("eps", raw, *u[t, :2])
        log.append(a)
        bit = (a == truth[:, t]) ^ (u[t, 2] < core.NOISE)
        if scope != "prior":
            w -= h[:, None, None] * core._grad("fail", raw, a, bit.astype(float), None).astype("f")
        if probe or scope != "random":
            N[j, a] += 1
            H[j, a] += bit
    pred = norm.transform(z) @ w.reshape(len(h), -1)
    return np.stack(log, axis=1), (pred.reshape(len(z), 16, 4) + scale * np.log(H / N)).argmax(2).T, N - 4


def audit(p):
    def read(a):
        return json.loads(a.read_text())

    ref = Path(__file__).resolve().parents[2]
    seal = read(ref / "experiments/results/2026-12-17-one-bit-intercept/capture-seal.json")
    lock = read(ref / "bias_stream/lock.json")["capture"]

    def bank(k):
        f = p / "gpujob/farm_voice/capture" / (k + ".pt")
        assert hashlib.sha256(f.read_bytes()).hexdigest() == seal["files"][f.name]
        t = read(p / "trial" / (k + ".json"))
        assert digest(t) == lock["hashes"][k]
        return torch.load(f, map_location="cpu", weights_only=True).float().numpy(), t

    data, practice = bank("practice")
    z, test = bank("audit")
    out = {}
    for i in range(32):
        ix, u = score.schedule(i, len(data))
        x = data[ix]
        truth = score.labels(practice, i, False)[:, ix]
        target = score.labels(test, i, False)
        for scope, scale in [("prior", 1), ("all", 0), ("random", 0.5), ("random", 1), ("all", 0.5), ("all", 1)]:
            a, b, n = run(x, z, truth, u, scope, scale)
            assert np.all(n.sum(1) == (4 + int(sum(u[4:, 0] < 0.1)) if scope == "random" else len(x)))
            if i == 0:
                altered = np.where(a == truth, truth, (truth + 1 + (a == ((truth + 1) % 4))) % 4)
                alt = run(x, z, altered, u, scope, scale)
                assert np.array_equal(alt[0], a) and np.array_equal(alt[1], b)
            cells = []
            for k in range(0, 16, 4):
                s = slice(k, k + 4)
                hit = b[s] == target[s]
                modal = target[s] == np.arange(4)[:, None]
                cells.append(
                    [int((a[s] == truth[s]).sum()), int(hit.sum()), int((hit & modal).sum()), int((hit & ~modal).sum())]
                )
            out.setdefault(scope + "_" + str(scale), []).append(cells)
    return out


if __name__ == "__main__":
    result = audit(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result, separators=(",", ":")) + "\n")
    for k, x in result.items():
        print(k, np.sum(x, axis=0).tolist())
