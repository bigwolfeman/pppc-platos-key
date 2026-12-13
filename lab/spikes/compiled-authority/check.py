"""Retrospective lookup only. See NOTES.md. Fail if the prompt was never scored."""

import json
import runpy
from collections import Counter, defaultdict
from pathlib import Path

from lab.authority.run import materialize, restore
from lab.authority.world import ACTIONS, CHAT_PREFIX, CHAT_SUFFIX, criterion

BASE = Path(__file__).resolve().parents[2]
ROOT = BASE / "experiments/results/2026-12-11-authority-follows-evidence"
LEX = BASE / "spikes/authority-lexical"
select = runpy.run_path(str(LEX / "check.py"))["select"]


def apply(name, incident):
    now = incident.split("\nCurrent reports:\n")[1]
    lines, table = now.split("\nCurrent lookup:\n")
    values = {line.split(": ")[0]: line.rsplit("; value ", 1)[1].removesuffix(".") for line in lines.splitlines()}
    destinations = dict(line.split(" -> ") for line in table.splitlines()[:3])
    return ACTIONS.index(destinations[values[name]])


def predict(review, context, incident, index):
    out = review["extracted"]
    if out is None:
        return None, None, 0
    length = max(len(t.split(": ")[-1].split()) for t in review["text"].split("; "))
    current = incident.split("\nCurrent reports:\n")[1].split("\nCurrent lookup:")[0]
    question = (
        CHAT_PREFIX
        + context
        + " Choose the report meeting the standing requirement.\n"
        + criterion(out, length)
        + "\nCurrent reports:\n"
        + current
        + "\nReply with only the selected report name."
        + CHAT_SUFFIX
    )
    labels, values, tokens = index[question]
    name = labels[values.index(max(values))]
    return apply(name, incident), select(out, incident), tokens


def main():
    memory = restore(ROOT / "prior", False)
    cases, _ = materialize(memory)
    h = {r["key"]: r for r in memory["records"]}
    rows = list(map(json.loads, (ROOT / "registered/rows.jsonl").read_text().splitlines()))
    index = {
        q.source_prompt: (q.source_labels, r["logits"]["direct"], r["tokens"]["direct"])
        for q, r in zip(cases, rows, strict=True)
    }
    strata = {
        (x["family"], x["criterion"]): x["word_match_solves_pair"]
        for x in json.loads((LEX / "strata.json").read_text())
    }
    stats = defaultdict(Counter)
    paired = defaultdict(lambda: defaultdict(list))
    for q, r in zip(cases, rows, strict=True):
        if r["view"] != "semantic":
            continue
        k = r["family"], r["criterion"]
        project = h[k[0]]
        review = project["review"][k[1]]
        source, lex, n = predict(review, project["scene"]["context"], q.prompts["incident"], index)
        for key, choice, call in [
            ("source", source, source is not None),
            ("lex", lex, False),
            ("cascade", lex if lex is not None else source, lex is None and source is not None),
        ]:
            right = choice == r["gold"]
            paired[key][k].append(right)
            stats[key].update(
                correct=int(right),
                wrong=int(choice is not None and not right),
                abstain=int(choice is None),
                calls=int(call),
                tokens=n if call else 0,
            )
    for method, buckets in paired.items():
        assert len(buckets) == 128 and all(len(v) == 2 for v in buckets.values())
        print(
            method,
            dict(stats[method]),
            "joint",
            sum(map(all, buckets.values())),
            "on lexical ties",
            sum(all(v) for k, v in buckets.items() if not strata[k]),
        )
    for a in ("detail", "criterion", "writer", "full", "compact", "direct", "oracle", "conflict"):
        groups = defaultdict(list)
        for r in rows:
            if r["view"] != "semantic":
                continue
            z = r["logits"][a]
            choice = z.index(max(z))
            choice = r["mapping"][choice] if a == "direct" else choice
            groups[r["family"], r["criterion"]].append(choice == r["gold"])
        print(
            a,
            "lexical / tied",
            *[sum(all(v) for k, v in groups.items() if strata[k] == flag) for flag in (True, False)],
        )


if __name__ == "__main__":
    main()
