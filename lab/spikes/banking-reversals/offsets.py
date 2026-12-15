"""Post-hoc specificity check with the same locked pairs. See NOTES.md."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "experiments/results/2026-12-14-archived-banking-consolidation"


def index(path):
    return {r["id"]: r for r in json.loads((DATA / path).read_text())}


def compare(pairs, truth, raw, arm):
    scores = {}
    for ids in pairs:
        rows = [truth[k] for k in ids]
        assert rows[0]["reward"] == rows[1]["reward"][::-1] and rows[0]["t"] == rows[1]["t"]
        y = [int(r["reward"][1] > r["reward"][0]) for r in rows]
        d = [raw[k]["ideal"][arm] for k in ids]
        m = [raw[k]["margins"]["native"] for k in ids]
        picks = {
            "parent": [int(v > 0) for v in m],
            "realized": [r["pred"][arm] for r in rows],
            "direction": [int(v > 0) for v in d],
        }
        assert all(d)
        for key, delta in [("own", d), ("mean", [sum(d) / 2] * 2), ("exchange", d[::-1])]:
            picks[key] = [int(a + b > 0) for a, b in zip(m, delta, strict=True)]
        for key, v in picks.items():
            t = scores.setdefault(key, {"complete": 0, "singles": 0, "same": 0, "different_from_own": 0})
            t["complete"] += int(v == y)
            t["singles"] += sum(a == b for a, b in zip(y, v, strict=True))
            t["same"] += int(v[0] == v[1])
            t["different_from_own"] += sum(a != b for a, b in zip(v, picks["own"], strict=True))
    return scores


if __name__ == "__main__":
    truth = index("rows.json")
    pairs = json.loads((HERE / "result.json").read_text())
    print(
        json.dumps(
            {
                group: {
                    arm: compare(pairs[group]["pairs"], truth, index(mode + "/rows.json"), arm)
                    for mode, arm in [("read", "one_one"), ("read", "four_one"), ("multi", "four_four")]
                }
                for group in ("all_exact", "hidden_exact")
            },
            indent=2,
            sort_keys=True,
        )
    )
