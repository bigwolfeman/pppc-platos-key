"""Exploratory oracle-project probe only. See NOTES.md."""

import json
import sys
from pathlib import Path

import numpy as np

from lab.lexical_binding.compare import parse
from lab.meaning.cases import materials
from lab.voice_transfer.prepare import read


def gram(questions):
    rows = [parse(r["prompt"])[1] for r in questions]
    vocab = sorted({w for x in rows for w in x})
    x = np.array([[q[w] for w in vocab] for q in rows])
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-15)
    return x @ x.T


def run(root):
    data = materials()
    truth = {r["id"]: r for r in data["truth"]}
    qs = data["questions"]
    banks = read(root / "read/gram.json")
    banks["lexical"] = [gram(qs[n : n + 20]) for n in range(0, 640, 20)]
    report = {}
    for key, bank in banks.items():
        for paired in (False, True):
            cases = {}
            for f, g in enumerate(bank):
                t = [truth[r["id"]] for r in qs[20 * f : 20 * f + 20]]
                w = np.zeros((2, 20))
                for i, r in enumerate(t):
                    if r["group"] == "familiar":
                        w[r["project"], i] = (2 * r["gold"] - 1) / 2
                if paired:
                    w = (w - w[::-1]) / 2
                scores = w @ np.array(g)
                for i, r in enumerate(t):
                    if r["group"] == "familiar":
                        continue
                    k = (f, r["group"])
                    cases.setdefault(k, []).append(int(scores[r["project"], i] > 0) == r["gold"])
            out = {}
            report[key + ("_opposed" if paired else "_own")] = out
            for label in ("novel", "agree", "other"):
                z = np.array([v for (f, g), v in sorted(cases.items()) if g.startswith(label)]).reshape(32, -1, 4)
                out[label] = [int(z.sum()), int(z.all(2).sum())]
    return report


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), sort_keys=True, indent=2))
