"""Look for changed output bias separately from the evidence representation. See NOTES.md."""

import json
import sys
from pathlib import Path

import numpy as np

from lab.evidence_width.cases import materials
from lab.voice_transfer.prepare import read


def analyze(root):
    labels = materials()["truth"]
    z = {r["id"]: r for r in read(root / "read/rows.json")}
    rows = [z[t["id"]] for t in labels]
    assert [(t["family"], t["group"], t["variant"], t["project"]) for t in labels] == [
        (f, g, v, p)
        for f in range(32)
        for g in ("novel0", "novel1", "familiar", "agree", "other")
        for v in (0, 1)
        for p in (0, 1)
    ]
    y = np.array([t["gold"] for t in labels]).reshape(32, 5, 4)
    m = np.array([r["views"] for r in rows]).reshape(32, 5, 4, 4)
    parent = m[:, :, :, 0]
    vote = m.mean(-1)
    assert np.allclose(vote.flatten(), [r["vote"] for r in rows], atol=1e-6)

    def summary(a):
        ok = (a > 0) == y
        return {
            "novel": int(ok[:, :2].sum()),
            "groups": int(ok[:, :2].all(2).sum()),
            "familiar": int(ok[:, 2].sum()),
            "agree": int(ok[:, 3].sum()),
            "other": int(ok[:, 4].sum()),
            "total": int(ok.sum()),
            "ties": int((a == 0).sum()),
        }

    signs = m[:, :2] > 0
    unanimous = (signs == signs[..., :1]).all(-1)
    report = {
        "unanimous_novel": int(unanimous.sum()),
        "unanimous_correct": int(((y[:, :2] == signs[:, :, :, 0]) & unanimous).sum()),
        "median_abs_parent": float(np.median(abs(parent[:, :2]))),
        "median_abs_vote": float(np.median(abs(vote[:, :2]))),
        "original": summary(parent),
        "vote": summary(vote),
    }
    for k in rows[0]["ideal"]:
        s = np.array([q["ideal"][k] for q in rows]).reshape(y.shape)
        report[k] = {"alone": summary(s), "median_abs_increment": float(np.median(abs(s[:, :2])))}
        for gain in [1, 2, 4]:
            report[k][f"original{gain}"] = summary(parent + gain * s)
            report[k][f"vote{gain}"] = summary(vote + gain * s)
    return report


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1])), sort_keys=True, indent=2))
