"""Closed one-bit replay; see NOTES.md. Current weights change, logged action and response do not."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from lab.bias_stream import core, score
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
    verify(v / "predict/picks.npz", read(ref / "receipts/trial-predict.json")["files"]["picks.npz"])
    orig = np.load(v / "predict/picks.npz")["y"]
    picks = {}
    for i in range(32):
        ix, _ = score.schedule(i, len(x))
        f = v / f"fit/ledger{i}.npz"
        verify(f, fh[f.name])
        log = np.load(f)
        j = core.NAMES.index("eps1_zero")
        a, b = log["actions"][j], log["bits"][j]
        for size in (1, 16, 64, 256, 616):
            W = np.zeros((4096, 16, 4), "f")
            norm = core.OnlineNormalizer(4096)
            updates = 0
            for start in range(0, 616, size):
                chunk = [norm.step(x[m]) for m in ix[start : start + size]]
                for step in range(8):
                    for offset, feat in enumerate(chunk):
                        t = start + offset
                        s = (feat @ W.reshape(4096, -1)).reshape(16, 4).astype("d")
                        g = core._grad("fail", s, a[:, t], b[:, t].astype("d"), None)
                        W -= feat[:, None, None] * g.astype("f")
                        updates += 1
                    if size == 616 and step == 0:
                        path = v / f"fit/{i}_616.npz"
                        verify(path, fh[path.name])
                        np.testing.assert_array_equal(W, np.load(path)["W"][core.WIDX["eps1_zero"]])
                        one = (norm.transform(z) @ W.reshape(4096, -1)).reshape(len(z), 16, 4).argmax(2).T
                        np.testing.assert_array_equal(one, orig[i, -1, j])
                        picks.setdefault("once", []).append(one.astype("u1"))
                del chunk
            assert updates == 616 * 8
            pred = (norm.transform(z) @ W.reshape(4096, -1)).reshape(len(z), 16, 4).argmax(2).T
            picks.setdefault(str(size), []).append(pred.astype("u1"))
        if i % 8 == 7:
            print(i + 1, flush=True)
    np.savez_compressed(out / "choices.npz", **{k: np.array(r) for k, r in picks.items()})
    h = hashlib.sha256((out / "choices.npz").read_bytes()).hexdigest()
    (out / "seal").write_text(h + "\n")
    verify(out / "choices.npz", h)
    data = np.load(out / "choices.npz")
    truth = np.stack([score.labels(read(v / "audit.json"), i, False) for i in range(32)])
    result = {}
    for k, y in data.items():
        correct = y == truth
        old = data["1"] == truth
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
