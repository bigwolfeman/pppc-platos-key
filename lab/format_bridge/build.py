"""Paired renderings of the same SQL operation; no cost labels or hidden state."""

import sqlite3
import sys
from pathlib import Path

import numpy as np

from lab.decision_replay.scorer import digest, write_json
from lab.query_voice import worlds
from lab.voice_transfer.prepare import require

HERE = Path(__file__).parent
STYLES = ("standard", "changed", "bullet", "record", "narrative", "percent", "sql", "words", "complement")
WORDS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
]


def draw():
    used = {(v["n"], v["q"], v["p"]) for r in worlds.draw().values() for g in r.values() for v in g}
    seq = 50000
    out = {}
    for mode, small in [("smoke", True), ("trial", False)]:
        rng = np.random.default_rng(20261218 + int(small))
        out[mode] = {}
        for role, count in [("practice", 16 if small else 32), ("audit", 8 if small else 256)]:
            cases = []
            size = 2 if role == "audit" else 1
            opt = [j for j in range(2, 98) if (j % 3 == 0) == (size == 2)]
            while len(cases) < count * size:
                n, q = int(rng.integers(300, 3201)), int(rng.integers(3, 15))
                ps = rng.choice(opt, size, replace=False).tolist()
                if any((n, q, p) in used for p in ps):
                    continue
                seq += 1
                for p in ps:
                    cases.append({"n": n, "q": q, "p": p, "seed": seq})
                    used.add((n, q, p))
            out[mode][role] = cases
    return out


def prompt(w, style, swap):
    if style in ("standard", "changed"):
        return worlds.prompt(w, swap, style == "changed")
    n, q, p = w["n"], w["q"], w["p"]
    a, b = ("East", "North") if swap else ("North", "East")
    query = "SELECT sum(v) FROM events WHERE k=1"
    common = "Use SQLite in memory. Rows are shuffled, k and v are integers and there is no existing index."
    objective = (
        "Which plan uses fewer SQLite VM instructions in total, including index creation? Reply only North or East."
    )
    plans = f"{a}: scan the whole table per execution. {b}: create a non-covering index on k once and use it for all executions."
    if style == "bullet":
        return f"{common}\n- rows in events: {n}\n- fraction matching k=1: {p}% (round down)\n- executions: {q}\n- query: {query}\n{plans}\n{objective}"
    if style == "record":
        return f"SQLite | memory | events(k INT,v INT) | shuffled | rows={n} | initial indexes=none | repeats={q} | match=floor(rows*{p}/100) | {query} | {a}=repeated full scan | {b}=build non-covering k index once + indexed reads | minimize total VM instructions including build. North or East only."
    if style == "narrative":
        return f"A report will run {q} times on a shuffled in-memory SQLite table of {n} rows. Both columns are integers. The query is {query}. It returns a sum over {p}% of the rows, rounding the number of matching rows down. There are no indexes yet. We could create a non-covering k index once and use it ({b}), or scan the whole table each time ({a}). {objective}"
    if style == "percent":
        return f"{p}% of the {n} entries in events satisfy k=1 (round down). {common} We must run {query} exactly {q} times. {plans} {objective}"
    if style == "sql":
        return f"{query};\n{objective}\n{plans}\n{common} Repeat that query {q} times. The table has {n} rows. The matching row count is {p}% of the table rounded down."
    if style == "words":
        return f"{common} Execute {query} exactly {WORDS[q]} times. The table contains {n} rows. A fraction of {p}% qualifies (round down). {plans} {objective}"
    if style == "complement":
        return f"{common} The share failing k=1 is nominally {100 - p}%. Use 100% minus that share for the matching fraction, rounding the number of matching rows down. There are {n} rows in events. Run {query} a total of {q} times. {plans} {objective}"
    raise ValueError(style)


def render(group):
    out = {}
    for role, rows in group.items():
        out[role] = []
        for style in STYLES:
            for w in rows:
                for swap in [False, True]:
                    text = prompt(w, style, swap)
                    require(
                        str(w["n"]) in text
                        and (str(w["p"]) if style != "complement" else str(100 - w["p"])) in text
                        and (WORDS[w["q"]] if style == "words" else str(w["q"])) in text,
                        "render",
                    )
                    out[role].append({"id": digest(text), "prompt": text})
    return out


def build(root):
    for mode, group in draw().items():
        p = root / mode
        p.mkdir(exist_ok=False)
        data = render(group)
        write_json(p / "tasks.json", group)
        write_json(p / "bank.json", data)
        write_json(
            root / (mode + "-info.json"),
            {"bank": digest(data), "hashes": {"tasks": digest(group)}, "sqlite": sqlite3.sqlite_version},
        )


if __name__ == "__main__":
    build(Path(sys.argv[1]))
