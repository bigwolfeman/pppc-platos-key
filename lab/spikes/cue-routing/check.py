"""Read-only diagnostic. See NOTES.md. No imports from the original analysis."""

import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "experiments/results/2026-12-11-self-cued-rule-application/rows.jsonl"


def choice(r, arm):
    scores = r["logits"][arm]
    return r["order"][scores.index(max(scores))]


def report(groups):
    result = defaultdict(int)
    for rows in groups.values():
        assert len(rows) == 6 and len({tuple(r["order"]) for r in rows}) == 6
        first = rows[0]
        same = first["inferred_scope"] == first["direct_scope"]
        cue = ("default_text", "exception_text")[first["inferred_scope"]]
        gold = first["gold"]
        choices = {choice(r, "base") for r in rows}
        if len(choices) == 1:
            result["unanimous"] += 1
            result["unanimous_correct"] += int(gold in choices)
        if same:
            result["classifiers_agree"] += 1
            result["agree_correct"] += int(first["scope"] == first["inferred_scope"])
        for r in rows:
            before, after = choice(r, "base"), choice(r, cue)
            result["agree_else_base"] += int((after if same else before) == gold)
            if before != after:
                result["changes"] += 1
                for arm in ("copy7", "copy15", "projection"):
                    result[arm + "_equals_change"] += int(choice(r, arm) == after)
        for subset in combinations(rows, 3):
            balanced = all(len({r["order"][i] for r in subset}) == 3 for i in range(3))
            key = "balanced" if balanced else "other"
            pooled = [sum(r["logits"]["base"][r["order"].index(a)] for r in subset) for a in range(3)]
            result[key + "_total"] += 1
            result[key + "_correct"] += int(pooled.index(max(pooled)) == gold)
            result[key + "_ties"] += int(pooled.count(max(pooled)) > 1)
    return dict(result)


if __name__ == "__main__":
    cases = defaultdict(lambda: defaultdict(list))
    for line in DATA.read_text().splitlines():
        row = json.loads(line)
        cases[row["binding"]][row["family"], row["scope"]].append(row)
    print(json.dumps({b: report(g) for b, g in cases.items()}, indent=2))
