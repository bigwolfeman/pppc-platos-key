"""Explore gate-only updates on an already observed cohort. See NOTES.md."""

import json
import sys
from pathlib import Path

import numpy as np
import torch


def data(p, k):
    x = torch.load(p / "gpujob/farm_voice/capture" / (k + ".pt"), map_location="cpu", weights_only=True)["x"]
    return x.double().numpy().reshape(-1, 6, 2, 4096).mean(2)


def run(p):
    x = data(p, "practice")
    z = data(p, "audit")
    m = np.load(p / "trial/route/fit/models.npz")["models"]
    scores = np.load(p / "trial/route/predict/scores.npz")
    j = np.arange(len(z)) // 16
    pred = np.einsum("ijk,ilk->ijl", z, m[j, :, :-1]) + m[j, None, :, -1]
    branches = pred[:, :, 1:] > 0
    gate = pred[:, :, 0] > 0
    truth = np.broadcast_to([False, False, True, True, True, False], gate.shape)
    route = lambda flag: np.where(flag, branches[:, :, 1], branches[:, :, 0])
    assert np.array_equal(route(gate), scores["switch"] > 0) and np.array_equal(route(truth), scores["oracle_gate"] > 0)
    # Fixed primal products; solving in the calibration span avoids any 4096-square fits.
    a = x[:, [0, 2, 1, 4]].transpose(1, 0, 2).reshape(-1, 4096)
    mu = a.mean(0)
    a -= mu
    gram = a @ a.T
    cross = (z - mu) @ a.T
    all_gates = {"frozen": [gate], "sign": [truth]}
    choices = [np.arange(32)] + [np.random.default_rng(s).permutation(32) for s in range(31)]
    for k in [0, 1, 2, 4, 8, 16, 32]:
        for take in choices if 0 < k < 32 else choices[:1]:
            ix = np.r_[np.arange(64), 64 + take[:k], 96 + take[:k]]
            cls = (ix // 32) % 2
            grp = ix // 32
            v = (np.arange(max(grp) + 1)[:, None] == grp).astype("d")
            v /= v.sum(1, keepdims=True)
            g = gram[np.ix_(ix, ix)]
            u = cross[:, :, ix]
            c = v @ g @ v.T
            sim = u @ v.T
            ids = np.argmax(2 * sim - np.diag(c), axis=-1)
            all_gates.setdefault("centroid_" + str(k), []).append(ids % 2 == 1)
            h = np.arange(len(c)) % 2 * 2 - 1
            all_gates.setdefault("mean_" + str(k), []).append((sim - c.mean(0)) @ h > 0)
            y = cls * 2 - 1
            K = g - g.mean(0) - g.mean(1)[:, None] + g.mean()
            W = np.linalg.solve(K + 0.01 * np.trace(K) / len(y) * np.eye(len(y)), y)
            all_gates.setdefault("ridge_" + str(k), []).append(
                (u - u.mean(-1, keepdims=True) - g.mean(0) + g.mean()) @ W > 0
            )
    assert np.array_equal(all_gates["mean_0"][0], gate)
    costs = np.load(p / "trial/grade/cost.npz")["observations"][:, :, :2]
    idx = np.array([0, 0, 1, 1, 1, 1])
    pay = costs[:, idx]
    best = pay.min(-1)
    flip = np.sign(costs[:, :, 0] - costs[:, :, 1]).prod(1) < 0
    out = {}
    for key, seq in all_gates.items():
        measures = []
        for flag in seq:
            pick = route(flag)
            actual = np.where(pick, pay[:, :, 1], pay[:, :, 0])
            good = actual == best
            loss = actual / best - 1
            correct = flag == truth
            res = []
            for cols in ([0, 2], [1, 4], [3, 5]):
                res.append(
                    [
                        int(correct[:, cols].sum()),
                        int(good[:, cols].sum()),
                        float(loss[:, cols].mean()),
                        int((flip & good[:, cols].all(1)).sum()),
                    ]
                )
            measures.append(res)
        out[key] = {
            k0: fn(measures, axis=0).tolist() for k0, fn in [("min", np.min), ("max", np.max), ("mean", np.mean)]
        }
        out[key]["first"] = measures[0]
    return out


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False) + "\n")
