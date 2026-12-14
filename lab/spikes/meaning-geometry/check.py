"""Purely descriptive postscore alignment of unseen A and C views. See NOTES.md."""

import json
import sys
from pathlib import Path

import numpy as np

from lab.meaning.cases import materials
from lab.voice_transfer.prepare import read


def analyze(root):
    data = materials()
    truth = {r["id"]: r for r in data["truth"]}
    rows = [truth[r["id"]] for r in data["questions"]]
    grams = read(root / "read/gram.json")
    result = {}
    for k, bank in grams.items():
        assert np.asarray(bank).shape == (32, 20, 20)
        per = []
        for fam, gram in enumerate(bank):
            group = rows[20 * fam : 20 * fam + 20]
            assert all(x["family"] == fam for x in group)
            mat = np.asarray(gram)
            assert np.allclose(mat, mat.T, atol=1e-5) and np.allclose(mat.diagonal(), 1, atol=0.001)

            def indices(p, wording, group=group):
                return [i for i, r in enumerate(group) if r["project"] == p and r["group"].startswith(wording)]

            signed = []
            for p in (0, 1):
                a = indices(p, "familiar")
                c = indices(p, "novel")
                assert len(a) == 2 and len(c) == 4
                old = np.asarray([2 * group[i]["gold"] - 1 for i in a])
                new = np.asarray([2 * group[i]["gold"] - 1 for i in c])
                signed.extend((new * (mat[np.ix_(c, a)] @ old) / 2).tolist())
            per.append(signed)
        x = np.array(per)
        rng = np.random.default_rng(0)
        i = rng.integers(32, size=(10000, 32))
        result[k] = {
            "signed_mean": float(x.mean()),
            "above_zero": int((x > 0).sum()),
            "ties": int((x == 0).sum()),
            "n": int(x.size),
            "positive_families": int((x.mean(1) > 0).sum()),
            "interval": np.percentile(x[i].mean((1, 2)), [2.5, 97.5]).tolist(),
            "by_family": x.mean(1).tolist(),
        }
    return result


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1])), sort_keys=True, indent=2))
