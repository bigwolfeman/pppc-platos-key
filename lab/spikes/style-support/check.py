"""Diagnostic on a closed cohort. See NOTES.md."""

import sys
from pathlib import Path

import numpy as np
import torch

from lab.decision_replay.scorer import write_json
from lab.query_voice.offline import load


def run(root):
    def features(role):
        x = torch.load(root / "gpujob/farm_voice/capture" / (role + ".pt"), map_location="cpu", weights_only=True)["x"]
        return x.double().numpy().reshape(9, -1, 2, 4096).mean(2)

    x = features("practice")
    test = features("audit")[2:]
    t = root / "trial"
    center = x.mean(1)
    rad = np.linalg.norm(x - center[:, None, :], axis=-1).max(1) * x.shape[1] / (x.shape[1] - 1)
    pred = load(t / "blind/predict/scores.npz")
    proxy = load(t / "predict/scores.npz")["proxy"][2:]
    dist = np.sum(test**2, axis=2)[:, :, None] + np.sum(center**2, axis=1) - 2 * test @ center.T
    truth = np.arange(2, 9)[:, None]
    plans = {}
    out = {}
    for label in ("familiar", "unseen"):
        d = dist.copy()
        if label == "unseen":
            d[np.arange(7), :, np.arange(2, 9)] = np.inf
        ids = d.argmin(2)
        assert np.array_equal(ids, pred[label])
        ratio = np.sqrt(d.min(2)) / rad[ids]
        gate = ratio <= 1
        plans[label] = {
            "always": pred["nearest_" + label],
            "no_gate": pred["original"],
            "gated": np.where(gate, pred["nearest_" + label], pred["original"]),
            "proxy_fallback": np.where(gate, pred["nearest_" + label], proxy),
        }
        out[label] = {
            "accepted": int(gate.sum()),
            "correct_template": int(((ids == truth) & gate).sum()),
            "by_style": gate.sum(1).tolist(),
            "ratios": np.percentile(ratio, [0, 25, 50, 75, 100]).tolist(),
        }
    u = load(t / "grade/cost.npz")["observations"][:, :2]
    best = u.min(1)
    for label, q in plans.items():
        for k, v in q.items():
            y = np.where(v > 0, u[:, 1], u[:, 0])
            out[label][k] = {"optimal": int((y == best).sum()), "regret": float(np.mean((y - best) / best))}
    return out


if __name__ == "__main__":
    write_json(Path(sys.argv[2]), run(Path(sys.argv[1])))
