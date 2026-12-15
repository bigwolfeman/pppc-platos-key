"""See NOTES.md. Pure re-indexing of frozen actions and rewards. No cross-window pairs."""

import json
import sys
from collections import defaultdict
from pathlib import Path


def match(rows, qs, category, exact):
    bins = defaultdict(lambda: [[], []])
    for r in rows:
        if r["stream"] == "farm" or (category != "all" and r["category"] != category) or len(set(r["reward"])) != 2:
            continue
        lines = qs[r["id"]]["prompt"].splitlines()[1:3]
        actions = dict(l.split(": ", 1) for l in lines)
        names = ["River", "Stone"]
        order = sorted(actions.values())
        if len(set(order)) != 2:
            raise ValueError("indistinguishable")
        key = r["stream"], r["t"], r["form"], tuple(lines if exact else order)
        win = int(r["reward"][1] > r["reward"][0])
        g = order.index(actions[names[win]])
        picked = {a: order.index(actions[names[j]]) for a, j in {**r["pred"], "baseline": r["baseline"]}.items()}
        bins[key][g].append((r["id"], picked))
    result = []
    for left, right in bins.values():
        result.extend(zip(sorted(left), sorted(right), strict=False))
    return result


def summary(pairs, one, multi):
    scores = {}
    for left, right in pairs:
        for a in left[1]:
            l, r = left[1][a], right[1][a]
            x = scores.setdefault(a, [0, 0, 0])
            x[0] += int(l == 0 and r == 1)
            x[1] += int(l == 0) + int(r == 1)
            x[2] += int(l == r)
        for a, m in [("one_one", one), ("four_one", one), ("four_four", multi)]:
            x = scores.setdefault("sign_" + a, [0, 0, 0])
            p = []
            for i, obj in (left, right):
                v = m[i]["ideal"][a]
                p.append(None if v == 0 else (obj["native"] ^ int(m[i]["margins"]["native"] > 0) ^ int(v > 0)))
            x[0] += int(p == [0, 1])
            x[1] += int(p[0] == 0) + int(p[1] == 1)
            x[2] += int(p[0] == p[1] and p[0] is not None)
    return {"n": len(pairs), "pairs": [[l[0], r[0]] for l, r in pairs], "complete_singles_same": scores}


def run(root):
    def index(name):
        return {x["id"]: x for x in json.loads((root / name).read_text())}

    qs = index("questions.json")
    one = index("field_views/read/rows.json")
    multi = index("field_views/multi/rows.json")
    rows = list(index("graded.json").values())
    return {
        f"{c}_{'exact' if exact else 'unordered'}": summary(match(rows, qs, c, exact), one, multi)
        for exact in [False, True]
        for c in ("all", "hidden", "fully_specified")
    }


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2, sort_keys=True))
