"""No predictor training: parse what the actor sees. See NOTES.md."""

import hashlib
import json
import re
import sys
from pathlib import Path


def net(body, days, catalog):
    if body == "no planting":
        return 0
    total = 0
    for batch in body.split("; "):
        at, items = batch.split(": ")
        if not at.startswith("D"):
            raise ValueError(at)
        dates = [int(d) for d in at[1:].split(",")]
        for part in items.split(" + "):
            n, name = part.split()[:2]
            cost, grow, gross = catalog[name]
            for day in dates:
                total += int(n) * ((gross if day + grow <= days else 0) - cost)
    return total


def choose(text):
    ctx, a, b, _ = text.splitlines()
    days = int(re.search(r"and (\d+) days;", ctx)[1])
    opt = dict(x.split(": ", 1) for x in (a, b))
    catalog = {name: (int(c), int(g), int(p)) for name, c, g, p in re.findall(r"(\w+) (\d+)/(\d+)/(\d+)", ctx)}
    values = [net(opt[n], days, catalog) for n in ["River", "Stone"]]
    return {"pick": int(values[1] > values[0]), "profit": values}


def run(mode, p):
    target = p / "calculator.json"
    lock = p / "calculator.sha"
    if mode == "choose":
        if not (p / "frozen.json").exists() or (p / "graded.json").exists():
            raise ValueError("not between seals")
        choices = {
            r["id"]: choose(r["prompt"])
            for r in json.loads((p / "questions.json").read_text())
            if r["stream"] == "farm"
        }
        if len(choices) != 40:
            raise ValueError("coverage")
        with target.open("x") as f:
            json.dump(choices, f, sort_keys=True)
        lock.write_text(hashlib.sha256(target.read_bytes()).hexdigest())
        print("arithmetic sealed", lock.read_text())
    elif mode == "verify":
        if hashlib.sha256(target.read_bytes()).hexdigest() != lock.read_text():
            raise ValueError("changed")
        choices = json.loads(target.read_text())
        rows = json.loads((p / "graded.json").read_text())
        for g in ("d3", "d5"):
            sub = [r for r in rows if r["group"] == g]
            profits = best = success = 0
            for r in sub:
                c = choices[r["id"]]
                profits += sum(a == b for a, b in zip(c["profit"], r["profit"], strict=True))
                i = c["pick"]
                best += r["reward"][i] == max(r["reward"])
                success += r["success"][i]
            print(g, len(sub), "exact profits", profits, "best available", best, "reference reached", success)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]))
