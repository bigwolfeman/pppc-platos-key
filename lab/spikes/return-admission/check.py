"""Admission diagnostic for the closed SQLite trial. See NOTES.md."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

RECORDS = Path(__file__).resolve().parents[2] / "experiments/results"
OLD = RECORDS / "2026-12-16-nearby-semantic-changes"
NEW = RECORDS / "2026-12-17-return-trained-switch"


def read(p):
    return json.loads(p.read_text())


def inputs(root, source, role):
    name = role + ".pt"
    p = root / "gpujob/farm_voice/capture" / name
    assert hashlib.sha256(p.read_bytes()).hexdigest() == read(source / "capture-seal.json")["files"][name]
    x = torch.load(p, map_location="cpu", weights_only=True)["x"]
    return x.double().numpy().reshape(-1, 2, 4096).mean(1)


def ridge(x, y):
    weights = np.where(y > 0, 0.5 / sum(y > 0), 0.5 / sum(y < 0))
    mu = weights @ x
    d = (x - mu) * np.sqrt(weights[:, None])
    g = d @ d.T
    w = d.T @ np.linalg.solve(g + np.eye(len(g)) * 0.01 * np.trace(g), y * np.sqrt(weights))
    return w, -w @ mu


def collect(old, training, audit):
    logs = read(NEW / "log.json")
    forms = old.reshape(32, 6, 4096)[:, [0, 2]].reshape(-1, 4096)
    out = {}
    models = []
    for i, log in enumerate(logs):
        batch = training[i * 48 : (i + 1) * 48]
        x = batch[log["uniform.16"]["indices"]]
        z = audit[i * 96 : (i + 1) * 96]
        center = x.mean(0)
        dist = np.linalg.norm(z - center, axis=1)
        radius = np.max(np.linalg.norm(x - center, axis=1)) * 16 / 15
        X = np.vstack([forms, x])
        y = np.r_[-np.ones(64), np.ones(16)]
        v, b = ridge(X, y)
        u, c = ridge(X, np.random.default_rng(i).permutation(y))
        models.append(np.r_[v, b])
        flags = {
            "old": np.zeros(96, bool),
            "new": np.ones(96, bool),
            "radius": dist <= radius,
            "nearest": dist < np.linalg.norm(z - forms.mean(0), axis=1),
            "ridge": z @ v + b > 0,
            "shuffled": z @ u + c > 0,
            "coin": np.random.default_rng(i + 640).random(96) < 0.5,
            "privileged": np.tile([True, True, False, False, False, False], 16),
        }
        for name, m in flags.items():
            out.setdefault(name, []).append(m)
    return {k: np.array(m).reshape(-1, 6) for k, m in out.items()}, np.stack(models)


def evaluate(flags):
    scores = np.load(NEW / "scores.npz")
    old = scores["frozen"]
    new = scores["uniform.16.sign"]
    ct = np.load(NEW / "cost.npz")["observations"][:, :, :2]
    paid = np.tile(ct, (1, 3, 1))
    oracle = paid.min(-1)
    out = {}
    for k, allow in flags.items():
        index = np.where(allow, new, old) > 0
        cost = np.where(index, paid[:, :, 1], paid[:, :, 0])
        u = {}
        for start, label in [(0, "trained"), (2, "transfer"), (4, "prior"), (None, "all")]:
            sl = slice(start, None if start is None else start + 2)
            achieved = cost[:, sl]
            best = oracle[:, sl]
            u[label] = {
                "accepted": int(allow[:, sl].sum()),
                "optimal": int((achieved == best).sum()),
                "regret": float(np.mean(achieved / best - 1)),
                "ticks": int(achieved.sum()),
            }
        out[k] = u
    return out


if __name__ == "__main__":
    past, root, out = map(Path, sys.argv[1:])
    training = inputs(root, NEW, "practice")
    audit = inputs(root, NEW, "audit")
    gates, models = collect(inputs(past, OLD, "practice"), training, audit)
    np.savez_compressed(out / "choices.npz", **gates)
    np.savez_compressed(root / "admission.npz", models=models)
    kept = np.load(root / "admission.npz")["models"]
    assert np.array_equal(
        gates["ridge"].ravel(),
        np.concatenate([x @ w[:-1] + w[-1] > 0 for x, w in zip(np.split(audit, 32), kept, strict=True)]),
    )
    data = evaluate(dict(np.load(out / "choices.npz")))
    (out / "result.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    for k, v in data.items():
        print(k, [(t["accepted"], t["optimal"], round(100 * t["regret"], 2)) for t in v.values()])
