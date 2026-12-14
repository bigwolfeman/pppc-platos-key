"""Retrospective, no call to a parent or branch. See NOTES.md."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np

from lab.binding.data import materials
from lab.voice_transfer.prepare import read


def summarize(root):
    truth = materials()["truth"]
    rows = {r["id"]: r for r in read(root / "read/rows.json")}
    ans = {}
    boot = np.random.default_rng(0).integers(32, size=(10000, 32))
    for arm in ["cold_ce", "cold_diff", "warm_ce", "warm_diff", "warm_swap"]:
        ans[arm] = {}
        for kind, group in [("conflict", 0), ("conflict", 1), ("agree", 0), ("unrelated", 0)]:
            cases = [r for r in truth if r["kind"] == kind and r["group"] == group]
            v = [rows[t["id"]] for t in cases]
            assert len(cases) == 128 and [(t["family"], t["variant"], t["project"]) for t in cases] == [
                (f, i, j) for f in range(32) for i in (0, 1) for j in (0, 1)
            ]
            y = np.array([t["gold"] for t in cases]).reshape(32, 2, 2)
            s = 2 * y - 1

            def m(key, vs=v):
                return np.array([r["scores"][key]["logits"][1] - r["scores"][key]["logits"][0] for r in vs]).reshape(
                    32, 2, 2
                )

            a = m("native")
            b = m(arm)
            r = np.array([z["ideal"][arm] for z in v]).reshape(32, 2, 2)

            def count(margin, y=y):
                ok = (margin > 0) == y
                return [int(ok.sum()), int(ok.all(2).sum()), int(ok.all((1, 2)).sum())]

            z = {
                "native": count(a),
                "actual": count(b),
                "correction": count(r),
                "ideal": {str(k): count(a + k * r) for k in (0.5, 1, 2, 4, 8, 16)},
                "median_correction": float(np.median(abs(r))),
                "median_parent": float(np.median(abs(a))),
                "correct_sign": int((r * s > 0).sum()),
                "wrong_sign": int((r * s < 0).sum()),
            }
            if kind == "conflict":
                d = (s * r).sum(2)
                dc = (s * b).sum(2)
                hit = d > 0
                lo, hi = np.percentile(hit[boot].mean((1, 2)), [2.5, 97.5])
                z.update(
                    direction=int(hit.sum()),
                    direction_ci=[float(lo), float(hi)],
                    direction_both_variants=int(hit.all(1).sum()),
                    actual_direction=int((dc > 0).sum()),
                    actual_direction_ties=int((dc == 0).sum()),
                    strict_both_signs=int((s * r > 0).all(2).sum()),
                )
                # With project-specific margins b_i + k d_i, enforce strict >0 for East, <=0 for North.
                feasible = 0
                for u, h, t in zip(a, r, y, strict=True):
                    edges = sorted(
                        {0.0, *[-x / w for x, w in zip(u.flat, h.flat, strict=True) if w != 0 and -x / w > 0]}
                    )
                    check = [edges[-1] + 1] + edges[1:] + [(x + w) / 2 for x, w in itertools.pairwise(edges)]
                    feasible += int(any(np.array_equal(u + scale * h > 0, t) for scale in check))
                z["oracle_single_gain"] = feasible
            ans[arm][kind + str(group)] = z
    return ans


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2, sort_keys=True))
