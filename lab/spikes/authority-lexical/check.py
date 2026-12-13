"""See NOTES.md; a fixed surface comparator on text, not the structured checker."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from lab.authority.history import ACTIONS
from lab.authority.run import materialize, restore


def words(s):
    return set(re.findall("[a-z]+", s.lower()))


def select(criterion, prompt):
    if criterion is None:
        return None
    current = prompt.split("\nCurrent reports:\n")[1]
    reports, lookup = current.split("\nCurrent lookup:\n")
    candidates = []
    for line in reports.splitlines():
        description, v = line.split(": ", 1)[1].rsplit("; value ", 1)
        candidates.append((len(words(description) & words(criterion)), v.removesuffix(".")))
    if candidates[0][0] == candidates[1][0]:
        return None
    table = dict(line.split(" -> ") for line in lookup.splitlines()[:3])
    return ACTIONS.index(table[max(candidates)[1]])


def main(folder, check_strata=False):
    mem = restore(folder, False)
    cases, _ = materialize(mem)
    archive = {r["key"]: r for r in mem["records"]}
    for mode in ("criterion", "extracted", "opposite"):
        buckets = defaultdict(list)
        c = Counter()
        for case in cases:
            r = case.row
            if r["view"] != "semantic":
                continue
            family = archive[r["family"]]
            p = r["criterion"]
            goal = family["scene"]["traits"][p ^ int(mode == "opposite")]["name"]
            if mode == "extracted":
                goal = family["review"][p]["extracted"]
            pred = select(goal, case.prompts["incident"])
            ok = pred == r["gold"]
            c.update(correct=int(ok), abstain=int(pred is None), wrong=int(not ok and pred is not None))
            buckets[r["family"], p].append(ok)
        assert len(buckets) == 128 and all(len(v) == 2 for v in buckets.values())
        both = [all(buckets[key]) for key in sorted(buckets)]
        if mode == "criterion":
            strata = [
                {"family": k, "criterion": p, "word_match_solves_pair": all(buckets[k, p])} for k, p in sorted(buckets)
            ]
            if check_strata:
                assert strata == json.loads(Path(__file__).with_name("strata.json").read_text())
        print(
            mode,
            dict(c),
            "pairs",
            sum(both),
            "both policies",
            sum(x and y for x, y in zip(both[::2], both[1::2], strict=True)),
        )

    return strata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder, check_strata=True)
