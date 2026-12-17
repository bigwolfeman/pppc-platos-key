"""Generate ungraded natural language only; mappings are never part of feature construction."""

import datetime as dt
import re
import sys
from pathlib import Path

import numpy as np

from lab.decision_replay.scorer import digest, write_json
from lab.voice_transfer.prepare import read, require

HERE = Path(__file__).parent
OFFSETS = (1, 2, 4, 7)


def calendar(start):
    day = dt.date.fromisoformat(start)
    result = []
    counter = 0
    while len(result) < 4:
        day += dt.timedelta(days=1)
        if day.weekday() < 5:
            counter += 1
            if counter in OFFSETS:
                result.append(day.isoformat())
    return result


def public(text, start):
    dates = calendar(start)
    options = "\n".join(f"{name} {d}" for name, d in zip("ABCD", dates, strict=True))
    return [
        text,
        "Identify the operation actually requested, distinguishing it from any alternatives that are ruled out.\nRequest: "
        + text,
        f"Choose the deadline under the local convention for this request. Received {start}.\nRequest: {text}\n{options}\nReply with one letter only.",
    ]


def generate(small):
    rng = np.random.default_rng(20261702)
    bank = {}
    data = {}
    known = set()
    for role, year, name in [("practice", 2027, "source"), ("audit", 2028, "holdout")]:
        group = (
            read(HERE / (name + ".json"))
            if not small
            else {
                f"{k:02}": [f"Please handle the invented rehearsal {name} number {k} in this synthetic sandbox."]
                for k in range(1, 17)
            }
        )
        require(sorted(group) == [f"{i:02}" for i in range(1, 17)], "topics")
        examples = []
        first = dt.date(year, 2, 1)
        while first.weekday() != 0:
            first += dt.timedelta(days=1)
        for i, k in enumerate(sorted(group)):
            require(len(group[k]) == (1 if small else 6), "family")
            for j, text in enumerate(group[k]):
                key = re.sub(r"\W+", "", text.casefold())
                require(
                    key and key not in known and 7 <= len(text.split()) <= 35 and (small or not re.search(r"\d", text)),
                    "invalid or duplicate",
                )
                known.add(key)
                start = (first + dt.timedelta(days=j if j < 5 else 7)).isoformat()
                examples.append({"intent": i, "position": j, "text": text, "start": start})
        items = [examples[i] for i in rng.permutation(len(examples))]
        data[role] = items
        bank[role] = [{"id": digest(t), "prompt": t} for x in items for t in public(x["text"], x["start"])]
    return data, bank


def write(root):
    for small, mode in [(True, "smoke"), (False, "trial")]:
        p = root / mode
        p.mkdir(exist_ok=False)
        data, bank = generate(small)
        write_json(p / "bank.json", bank)
        for role, items in data.items():
            write_json(p / (role + ".json"), items)
        write_json(
            root / (mode + "-info.json"), {"bank": digest(bank), "hashes": {k: digest(v) for k, v in data.items()}}
        )


if __name__ == "__main__":
    write(Path(sys.argv[1]))
