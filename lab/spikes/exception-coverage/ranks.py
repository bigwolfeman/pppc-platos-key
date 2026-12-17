"""See NOTES.md. Reconstruct rankings before grading against the archived task outcomes."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from lab.bias_stream import core, score
from lab.decision_replay.scorer import digest


def run(p):
    v = p / "trial"
    ref = Path(__file__).resolve().parents[2] / "experiments/results/2026-12-17-one-bit-intercept"

    def read(path):
        return json.loads(path.read_text())

    def verify(path, sha):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha

    f = p / "gpujob/farm_voice/capture/audit.pt"
    verify(f, read(ref / "capture-seal.json")["files"][f.name])
    z = torch.load(f, map_location="cpu", weights_only=True).float().numpy()
    fh = read(ref / "receipts/trial-fit.json")["files"]
    verify(v / "predict/picks.npz", read(ref / "receipts/trial-predict.json")["files"]["picks.npz"])
    picks = np.load(v / "predict/picks.npz")["y"]
    ordered = []
    j = core.NAMES.index("eps1_zero")
    for i in range(32):
        a = v / f"fit/{i}_616.npz"
        b = v / f"fit/ledger{i}.npz"
        verify(a, fh[a.name])
        verify(b, fh[b.name])
        snap = np.load(a)
        hist = np.load(b)
        probes = score.schedule(i, len(z))[1][:, 0] < 0.1
        idx = hist["actions"][j][:, probes]
        bits = hist["bits"][j][:, probes]
        prior = np.stack([(1 + ((idx == k) * bits).sum(1)) / (4 + (idx == k).sum(1)) for k in range(4)], axis=1).argmax(
            1
        )
        X = z - snap["mu_sum"] / 616
        X = (X / np.linalg.norm(X, axis=1, keepdims=True)).astype("f")
        logits = (X @ snap["W"][core.WIDX["eps1_zero"]].reshape(4096, 64)).reshape(616, 16, 4).transpose(1, 0, 2)
        rank = np.argsort(-logits, axis=2, kind="stable")
        np.testing.assert_array_equal(rank[:, :, 0], picks[i, -1, j])
        ordered.append((rank, prior))
    test = read(v / "audit.json")
    assert digest(test) == read(ref.parents[2] / "bias_stream/lock.json")["capture"]["hashes"]["audit"]
    records = []
    for i, (rank, b) in enumerate(ordered):
        t = score.labels(test, i, False)
        miss = b[:, None] != t
        local = (rank == t[:, :, None]).argmax(-1)
        alt = rank[rank != b[:, None, None]].reshape(16, 616, 3)
        pos = (alt == t[:, :, None]).argmax(-1)
        both = rank[:, :, 0] == b[:, None]
        entries = []
        for k in range(0, 16, 4):
            s = slice(k, k + 4)
            m = miss[s]
            count = lambda a, n: np.bincount(a, minlength=n).tolist()
            entries.append(
                {
                    "all": count(local[s].ravel(), 4),
                    "miss": count(local[s][m], 4),
                    "distinct": count(pos[s][m], 3),
                    "duplicates": int((both[s] & m).sum()),
                }
            )
        records.append(entries)
    return records


if __name__ == "__main__":
    rows = run(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(rows, separators=(",", ":")) + "\n")
    for i in range(4):
        print(i, {k: np.sum([r[i][k] for r in rows], axis=0).tolist() for k in rows[0][i]})
