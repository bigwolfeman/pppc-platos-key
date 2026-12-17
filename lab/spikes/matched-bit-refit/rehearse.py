"""Closed one-bit replay; see NOTES.md. Current weights change, logged action and response do not."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from lab.bias_stream import core, score
from lab.deadline.learn import unit
from lab.decision_replay.scorer import digest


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

    x, _ = bank("practice")
    z, _ = bank("audit")
    fh = read(ref / "receipts/trial-fit.json")["files"]
    out.mkdir(exist_ok=False)
    mu = x.mean(0)
    x = unit(x - mu).astype("f")
    z = unit(z - mu).astype("f")
    picks = {}
    for i in range(32):
        ix, _ = score.schedule(i, len(x))
        f = v / f"fit/ledger{i}.npz"
        verify(f, fh[f.name])
        log = np.load(f)
        j = core.NAMES.index("eps1_zero")
        a, b = log["actions"][j], log["bits"][j]
        for shuffle in (False, True):
            W = np.zeros((4096, 16, 4), "f")
            order = np.arange(len(x))
            for step in range(1, 9):
                if shuffle and step > 1:
                    order = np.random.default_rng([20261730, i, step]).permutation(len(x))
                for t in order:
                    feat = x[ix[t]]
                    s = (feat @ W.reshape(4096, -1)).reshape(16, 4).astype("d")
                    grad = core._grad("fail", s, a[:, t], b[:, t].astype("d"), None)
                    W -= feat[:, None, None] * grad.astype("f")
                if step in (1, 2, 4, 8):
                    pred = (z @ W.reshape(4096, -1)).reshape(len(z), 16, 4).argmax(2).T
                    picks.setdefault(f"{int(shuffle)}_{step}", []).append(pred.astype("u1"))
    file = out / "picks.npz"
    np.savez_compressed(file, **picks)
    h = hashlib.sha256(file.read_bytes()).hexdigest()
    (out / "seal").write_text(h + "\n")
    verify(file, h)
    data = np.load(file)
    orig = out.parent / "refit64/forecast.npz"
    verify(orig, (Path(__file__).parent / "seal").read_text().strip())
    first = np.load(orig)["eps1_zero.centered"]
    assert all(np.array_equal(data[f"{k}_1"], first) for k in (0, 1))
    test = read(v / "audit.json")
    truth = np.stack([score.labels(test, i, False) for i in range(32)])
    result = {}
    for k, y in data.items():
        correct = y == truth
        old = first == truth
        rare = truth != np.tile(np.arange(4), 4)[None, :, None]
        cells = np.stack(
            [mask.reshape(32, 4, -1).sum(2) for mask in (correct, correct & ~old, ~correct & old, correct & rare)],
            axis=2,
        )
        result[k] = cells.tolist()
        print(k, cells.sum(0)[:, 0].tolist(), cells.sum(0)[2, 3])
    (out / "result.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
