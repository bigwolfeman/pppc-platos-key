"""Fixed threshold diagnostic; see NOTES.md. No paid compute or new observations."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from lab.bias_stream import core, score
from lab.decision_replay.scorer import digest

LIMITS = (0, 0.5, 1, 2, 4, 8)


def replay(x, z, actions, bits, u):
    norm = core.OnlineNormalizer(x.shape[1])
    w = np.zeros((x.shape[1], 16, 4), "f")
    j = np.arange(16)
    n = np.full((16, 4), 4.0)
    hits = np.ones((16, 4))
    prior = []
    candidate = []
    gap = []
    for i, item in enumerate(x):
        h = norm.step(item)
        s = (h @ w.reshape(len(h), -1)).reshape(16, 4).astype("d")
        b = (hits / n).argmax(1)
        c = s.argmax(1)
        prior.append(b)
        candidate.append(c)
        gap.append(s[j, c] - s[j, b])
        a = actions[:, i]
        bit = bits[:, i]
        np.testing.assert_array_equal(a, core._act("eps", s, *u[i, :2]))
        w -= h[:, None, None] * core._grad("fail", s, a, bit.astype("d"), None).astype("f")
        if u[i, 0] < 0.1:
            n[j, a] += 1
            hits[j, a] += bit
    s = (norm.transform(z) @ w.reshape(len(h), -1)).reshape(len(z), 16, 4).transpose(1, 0, 2)
    b = (hits / n).argmax(1)
    c = s.argmax(2)
    d = s.max(2) - s[j, :, b]
    return w, np.array(prior).T, np.array(candidate).T, np.array(gap).T, b[:, None], c, d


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
    result = []
    for i in range(32):
        perm, u = score.schedule(i, len(x))
        y = score.labels(train, i, False)[:, perm]
        t = score.labels(test, i, False)
        f = v / f"fit/ledger{i}.npz"
        verify(f, fh[f.name])
        j = core.NAMES.index("eps1_zero")
        hist = np.load(f)
        a, bit = hist["actions"][j], hist["bits"][j]
        assert np.array_equal(bit, (y == a) ^ (u[:, 2][None, :] < core.NOISE[:, None]))
        w, p0, c0, d0, b, c, d = replay(x[perm], z, a, bit, u)
        snap = v / f"fit/{i}_616.npz"
        verify(snap, fh[snap.name])
        np.testing.assert_array_equal(w, np.load(snap)["W"][core.WIDX["eps1_zero"]])
        np.testing.assert_array_equal(c, picks[i, -1, j])
        block = []
        for h in LIMITS:
            apply = (d > h) & (b != c)
            choice = np.where(apply, c, b)
            win = (choice == t) & (b != t)
            loss = (choice != t) & (b == t)
            opps = (b != c).sum(1)
            expected = apply.sum(1) * ((c == t).sum(1) - (b == t).sum(1)) / np.maximum(1, opps)
            sel = (d0 > h) & (p0 != c0)
            ips = (sel * bit * ((a == c0) / 0.925 - (a == p0) / 0.025)).sum(1)
            earned = (sel * ((c0 == y).astype(int) - (p0 == y))).sum(1)
            rr = []
            for k in range(0, 16, 4):
                r = slice(k, k + 4)
                mode = np.arange(4)[:, None]
                correct = choice[r] == t[r]
                rr.append(
                    [
                        int(apply[r].sum()),
                        int(win[r].sum()),
                        int(loss[r].sum()),
                        int(correct.sum()),
                        int((correct & (t[r] != mode)).sum()),
                        int((b[r] == mode).sum()),
                        float(expected[r].sum()),
                        float(ips[r].sum()),
                        int(earned[r].sum()),
                    ]
                )
            block.append(rr)
        result.append(block)
    return result


if __name__ == "__main__":
    data = run(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(np.array(data).sum(0).round(1).tolist())
