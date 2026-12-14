"""Only archived decisions. See NOTES.md."""

import json
import sys
from pathlib import Path

import numpy as np

from lab.voice_transfer.prepare import material, read


def analyze(root):
    cases = material()
    z = {r["id"]: r["scores"] for r in read(root / "read/rows.json")}
    for r in read(root / "references/rows.json"):
        z[r["id"]].update(r["scores"])
    truth = {r["id"]: r for r in cases["truth"]}
    prompts = {r["prompt"]: r["id"] for r in cases["questions"]}
    twins = {r["id"]: prompts[r["swapped"]] for r in cases["questions"]}
    pairs = [(i, twins[i]) for i, t in truth.items() if t["project"] == 0]
    assert len(pairs) == 128

    def margin(i, a):
        north, east = z[i][a]["logits"]
        return east - north

    def win(i, a):
        return int(margin(i, a) > 0) == truth[i]["gold"]

    def count(r):
        return int(np.count_nonzero(r))

    def shift(a, b):
        d = np.array([[margin(i, a) - margin(i, b) for i in pair] for pair in pairs])
        common = d.mean(1)
        opposed = (d[:, 0] - d[:, 1]) / 2
        correct = np.array([2 * truth[i]["gold"] - 1 for i, j in pairs]) * opposed
        assert np.isclose((d**2).sum(), 2 * (common @ common + opposed @ opposed))
        return {
            "common_square_share": float(common @ common / (common @ common + opposed @ opposed)),
            "correct_tie_wrong": [count(correct > 0), count(correct == 0), count(correct < 0)],
            "median_abs_common": float(np.median(abs(common))),
            "median_abs_opposed": float(np.median(abs(opposed))),
            "same_direction": count(d[:, 0] * d[:, 1] > 0),
            "opposite_direction": count(d[:, 0] * d[:, 1] < 0),
        }

    def transitions(a, b, p):
        subset = [i for i, t in truth.items() if t["project"] == p]
        x = np.array([win(i, a) for i in subset])
        y = np.array([win(i, b) for i in subset])
        return {
            "n": len(subset),
            "before": count(x),
            "after": count(y),
            "fixed": count(~x & y),
            "broken": count(x & ~y),
        }

    def pairwins(a):
        y = np.array([int(win(i, a)) + int(win(j, a)) for i, j in pairs])
        return [count(y == k) for k in range(3)]

    def scatter(comparisons):
        return {
            "n": len(comparisons),
            "different_margins": sum(a != b for a, b in comparisons),
            "different_choices": sum((a > 0) != (b > 0) for a, b in comparisons),
        }

    return {
        "shift_from_native": {a: shift(a, "native") for a in ("protected", "plain", "shuffled", "after_a")},
        "both_opposed_inputs_neither_one_both": {
            a: pairwins(a) for a in ("native", "protected", "plain", "shuffled", "after_a", "note", "history")
        },
        "transitions": {
            str(p): {
                a + "->" + b: transitions(a, b, p)
                for a, b in [("native", "after_a"), ("after_a", "protected"), ("after_a", "plain")]
            }
            for p in (0, 1)
        },
        "matched_replay": scatter(
            [(margin(i, "swap"), margin(twins[i], "protected")) for i in twins if truth[i]["project"] != -1]
        ),
        "unchanged_text": {
            a: scatter([(margin(i, a), margin(i, "native")) for i in twins if truth[i]["project"] == -1])
            for a in ("note", "history")
        },
    }


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1])), indent=2, sort_keys=True))
