"""Diagnostic: equal correction, alternate priors; only sealed raw decisions. See NOTES.md."""

import json
import sys
from pathlib import Path

import numpy as np

from lab.evidence_width.cases import materials
from lab.voice_transfer.prepare import read


def analyze(root):
    ref = read(root / "calibration/calibration.json")
    p0 = np.array([v["views"] for v in ref])
    base = p0[:, 0]
    avg = p0.mean(-1)
    slope = float((base @ avg) / (base @ base))
    truth = materials()["truth"]
    rows = {x["id"]: x for x in read(root / "read/rows.json")}
    ids = [t["id"] for t in truth]
    y = np.array([t["gold"] for t in truth]).reshape(32, 5, 2, 2)
    m = np.array([rows[i]["views"] for i in ids]).reshape(*y.shape, 4)
    parent = m[..., 0]
    average = m.mean(-1)

    def shift(k):
        a = np.array([rows[i]["scores"][k]["logits"] for i in ids]).reshape(*y.shape, 2)
        return a[..., 1] - a[..., 0] - parent

    delta = shift("views")

    def stats(v):
        hit = (v > 0) == y
        return {
            "quartets": int(hit[:, :2].all((2, 3)).sum()),
            "novel": int(hit[:, :2].sum()),
            "familiar": int(hit[:, 2].sum()),
            "agree": int(hit[:, 3].sum()),
            "unrelated": int(hit[:, 4].sum()),
            "all": int(hit.sum()),
        }

    modes = {
        "original": parent,
        "mean": average,
        "scalar_fit": slope * parent,
        "relist": (parent + m[..., 1]) / 2,
        "swap": (parent + m[..., 2]) / 2,
        "both": (parent + m[..., 3]) / 2,
    }
    ans = {
        "slope": slope,
        "held_delta": {k: stats(v + delta) for k, v in modes.items()},
        "prior_only": {k: stats(v) for k, v in modes.items()},
    }
    effect = {}
    for k in ("full", "learned", "random", "depth", "views", "views32", "sham", "swapped"):
        x = shift(k)
        z = x[:, :2]
        a = z.mean(-1)
        b = (z[..., 0] - z[..., 1]) / 2
        effect[k] = {
            "common_share": float((a * a).sum() / ((a * a + b * b).sum())),
            "opposite_signs": int((z.prod(-1) < 0).sum()),
            "with_vote": stats(average + x),
            "alone": stats(x),
        }
    ans["effects"] = effect
    # Hadamard contrasts of margins after canonical label alignment.
    design = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]) / 2
    energy = ((m[:, :2] @ design) ** 2).sum((0, 1, 2, 3))
    ans["novel_energy_fraction"] = (energy / energy.sum()).tolist()
    return ans


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1])), sort_keys=True, indent=2))
