"""Second pass with no extra outcomes. See NOTES.md; caller supplies a new scratch directory."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from fit import partial, ridge, targets

from lab.bias_stream import core, score
from lab.deadline.learn import unit
from lab.decision_replay.scorer import digest


def centered(x, z, a, bit):
    w = np.zeros((len(x[0]), 16, 4), "f")
    for t, v in enumerate(x.astype("f")):
        r = (v @ w.reshape(len(v), -1)).reshape(16, 4).astype("d")
        g = core._grad("fail", r, a[:, t], bit[:, t].astype("d"), None)
        w -= v[:, None, None] * g.astype("f")
    return (z.astype("f") @ w.reshape(len(x[0]), -1)).reshape(len(z), 16, 4).argmax(-1).T


def run(p, out):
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
        return torch.load(f, weights_only=True, map_location="cpu").double().numpy(), items

    x, train = bank("practice")
    z, _ = bank("audit")
    verify(v / "predict/picks.npz", read(ref / "receipts/trial-predict.json")["files"]["picks.npz"])
    picks = np.load(v / "predict/picks.npz")["y"]
    fh = read(ref / "receipts/trial-fit.json")["files"]
    out.mkdir(exist_ok=False)
    mu = x.mean(0)
    x = unit(x - mu)
    z = unit(z - mu)
    G = x @ x.T
    C = z @ x.T
    data = {}
    for i in range(32):
        ix, _ = score.schedule(i, len(x))
        f = v / f"fit/ledger{i}.npz"
        verify(f, fh[f.name])
        hist = np.load(f)
        g = G[np.ix_(ix, ix)]
        c = C[:, ix]
        a = x[ix]
        for source in ("eps1_zero", "eps1"):
            j = core.NAMES.index(source)
            actions = hist["actions"][j]
            bit = hist["bits"][j]
            prefix = source + "."
            data.setdefault(prefix + "online", []).append(picks[i, -1, j])
            data.setdefault(prefix + "centered", []).append(centered(a, z, actions, bit))
            for h, (acts, bits) in enumerate(zip(actions, bit, strict=True)):
                models = partial(g, c, acts, bits)
                if not i and not h:
                    Q, R = np.linalg.qr(a.T, mode="reduced")
                    t = targets(acts, bits)
                    direct = z @ Q @ np.linalg.solve(R @ R.T + 0.1 * np.eye(len(x)), R @ (t - t.mean(0))) + t.mean(0)
                    np.testing.assert_allclose(direct, models["uniform"], atol=1.0e-8)
                for name, values in models.items():
                    data.setdefault(prefix + name, []).append(values.argmax(1))
        y = score.labels(train, i, False)[:, ix]
        full = ridge(g, c, np.arange(len(x)), np.eye(4)[y].transpose(1, 0, 2).reshape(len(x), -1))
        data.setdefault("full", []).append(full.reshape(len(z), 16, 4).argmax(-1).T)
    file = out / "forecast.npz"
    np.savez_compressed(file, **{k: np.array(a, dtype="u1").reshape(32, 16, 616) for k, a in data.items()})
    h = hashlib.sha256(file.read_bytes()).hexdigest()
    (out / "seal").write_text(h + "\n")
    verify(file, h)
    test = read(v / "audit.json")
    truth = np.stack([score.labels(test, i, False) for i in range(32)])
    pred = np.load(file)
    result = {}
    for k, b in pred.items():
        prior = pred[k.split(".")[0] + ".online"] if k != "full" else pred["eps1_zero.online"]
        correct = b == truth
        old = prior == truth
        frequent = truth == np.tile(np.arange(4), 4)[None, :, None]
        cells = []
        for mask in (correct, correct & ~old, ~correct & old, correct & ~frequent):
            cells.append(mask.reshape(32, 4, -1).sum(-1))
        result[k] = np.stack(cells, 2).tolist()
        print(k, np.sum(cells[0], axis=0).tolist(), np.sum(cells[-1], axis=0)[2])
    (out / "result.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
