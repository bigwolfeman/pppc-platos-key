"""Post hoc, exact controlled grammar only. See NOTES.md."""

from __future__ import annotations

import json
from pathlib import Path

from lab.why.world import NAMES, trials


def pointer(readings, table, action):
    """Ambiguity means abstain; never inspect the current request."""
    names = [n for n, v in readings]
    if len(set(names)) != 2 or len(names) != 2 or len(table) != 3:
        return None
    if len({v for v, a in table}) != 3 or {a for v, a in table} != set(NAMES):
        return None
    mapping = dict(table)
    if not all(x in mapping for _, x in readings):
        return None
    hits = [n for n, v in readings if mapping[v] == action]
    return hits[0] if len(hits) == 1 else None


def parse(text):
    reports, tail = text.split("\nPrevious lookup:\n")
    lookup, review = tail.split("\nReview: The correct destination was ")
    return (
        [s.split(": ") for s in reports.splitlines()],
        [s.split(" -> ") for s in lookup.splitlines()],
        review.removesuffix("."),
    )


def main():
    path = (
        Path(__file__).resolve().parents[2]
        / "experiments/results/2026-12-11-reasons-across-actions/registered/feedback.jsonl"
    )
    history = {}
    cases = trials(False)
    for t in cases:
        old = t.prompt("answer").split("\nPrevious case:\n")[1].split("\nNew case:")[0]
        history[old] = pointer(*parse(old))
    memory = json.loads(json.dumps(history))
    assert len(memory) == 128 and all(memory.values())
    fixed = broken = symbolic = correct = 0
    for t, r in zip(cases, map(json.loads, path.read_text().splitlines()), strict=True):
        prefix, future = t.prompt("answer").split("\nNew case:")
        lesson = memory[prefix.split("\nPrevious case:\n")[1]]
        text = f"{prefix} Use {lesson}.\nNew case:{future}"
        assert text == t.prompt("which")
        new, table = future.strip().split("\nNew lookup:\n")
        numbers = dict(line.split(": ") for line in new.splitlines())
        lookup = dict(line.split(" -> ") for line in table.splitlines()[:3])
        destination = lookup[numbers[lesson]]
        if t.step == 0:
            continue
        symbolic += destination == NAMES[r["gold"]]
        old = r["logits"]["answer"]
        now = r["logits"]["which"]
        a = old.index(max(old)) == r["gold"]
        b = now.index(max(now)) == r["gold"]
        correct += b
        fixed += b and not a
        broken += a and not b
    pairs = [("a", 1), ("b", 1)]
    tab = list(zip([1, 2, 3], NAMES, strict=True))
    assert pointer(pairs, tab, NAMES[0]) is None and pointer(pairs, tab, NAMES[1]) is None
    print(
        len(memory),
        "unique lessons;",
        correct,
        "correct with archived reader;",
        fixed,
        "fixed;",
        broken,
        "broken;",
        symbolic,
        "symbolically solved",
    )


if __name__ == "__main__":
    main()
