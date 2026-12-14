"""No extra inference. See NOTES.md. Match all controls at the same idealized strength."""

import json
import sys
from pathlib import Path

import numpy as np

from lab.meaning.cases import materials
from lab.voice_transfer.prepare import read


def analyze(root):
    truth = materials()["truth"]
    group = [r["group"] for r in truth[:20]]
    assert group == ["novel0"] * 4 + ["novel1"] * 4 + ["familiar"] * 4 + ["agree"] * 4 + ["other"] * 4
    q = {r["id"]: r for r in read(root / "read/rows.json")}
    gate = read(root / "result.json")["calibrated_gain"]
    ids = [t["id"] for t in truth]
    assert [(r["family"], r["group"], r["variant"], r["project"]) for r in truth] == [
        (f, k, i, j)
        for f in range(32)
        for k in ("novel0", "novel1", "familiar", "agree", "other")
        for i in range(2)
        for j in range(2)
    ]
    y = np.array([r["gold"] for r in truth]).reshape(32, 5, 2, 2)
    sign = 2 * y - 1
    scores = np.array([q[i]["scores"]["native"]["logits"] for i in ids]).reshape(*y.shape, 2)
    m = scores[..., 1] - scores[..., 0]
    gain = np.where(abs(m) <= gate["threshold"], gate["low"], gate["high"])
    out = {}
    table = {}
    ix = np.random.default_rng(0).integers(32, size=(10000, 32))
    for key in ("wake", "sham", "rewrite", "oracle", "swapped", "literal", "meaning"):
        r = np.array([q[i]["ideal"][key] for i in ids]).reshape(y.shape)
        values = {}
        table[key] = {}
        out[key] = values
        d = (sign * r)[:, :2].sum(3)
        table[key]["directed"] = np.mean(d > 0, axis=(1, 2))
        table[key]["separation"] = d.mean((1, 2))
        values.update(
            directed=int((d > 0).sum()),
            signed_mean=float(d.mean()),
            median_abs_increment=float(np.median(abs(r[:, :2]))),
            median_abs_base=float(np.median(abs(m[:, :2]))),
        )
        for mode, z in [("signal", r), ("sum", m + r), ("gate", m + gain * r), ("four", m + 4 * r)]:
            ok = (z > 0) == y
            all4 = ok.all((2, 3))
            table[key][mode] = all4[:, :2].mean(1)
            table[key][mode + "_single"] = ok[:, :2].mean((1, 2, 3))
            values[mode] = {
                "novel_groups": int(all4[:, :2].sum()),
                "novel": int(ok[:, :2].sum()),
                "familiar": int(ok[:, 2].sum()),
                "agree": int(ok[:, 3].sum()),
                "other": int(ok[:, 4].sum()),
            }
        possible = 0
        for prev, inc, gold in zip(
            m[:, :2].reshape(-1, 4), r[:, :2].reshape(-1, 4), y[:, :2].reshape(-1, 4), strict=True
        ):
            edges = np.unique([0.0, *[-x / w for x, w in zip(prev, inc, strict=True) if w and -x / w > 0]])
            tests = [*edges[1:], *((edges[1:] + edges[:-1]) * 0.5), edges[-1] + 1]
            possible += int(any(np.array_equal(prev + scale * inc > 0, gold) for scale in tests))
        values["oracle_gain_groups"] = possible
    for key in ("rewrite", "oracle"):
        summary = {}
        for k in table[key]:
            v = table[key][k] - table["sham"][k]
            summary[k] = [float(v.mean()), *np.percentile(v[ix].mean(1), [2.5, 97.5]).tolist()]
        out[key + "_vs_sham"] = summary
    return out


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1])), sort_keys=True, indent=2))
