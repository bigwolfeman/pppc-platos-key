"""Public workloads, independent verified plans and their exact input transcript. See PROTOCOL.md."""

import random
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np

from lab.decision_replay.scorer import digest, write_json
from lab.voice_transfer.prepare import require

HERE = Path(__file__).parent


def draw():
    used = set()
    out = {}
    seed = 0
    for mode, small in [("smoke", True), ("trial", False)]:
        rng = np.random.default_rng(20261216 + int(small))
        out[mode] = {}
        streams = 1 if small else 32
        for role, count, paired in [
            ("source", 32 if small else 1024, False),
            ("matched", 12 * streams, True),
            ("separate", 24 * streams, False),
            ("audit", (12 if small else 24) * streams, True),
        ]:
            vals = []
            options = [j for j in range(2, 98) if (j % 3 == 0) == (role == "audit")]
            while len(vals) < count * (1 + int(paired)):
                n, q = int(rng.integers(300, 3201)), int(rng.integers(3, 15))
                ps = rng.choice(options, 1 + int(paired), replace=False).tolist()
                if any((n, q, p) in used for p in ps):
                    continue
                seed += 1
                for p in ps:
                    used.add((n, q, p))
                    vals.append({"n": n, "q": q, "p": p, "seed": seed})
            out[mode][role] = vals
    return out


def prompt(case, swap=False, alt=False):
    n, q, p = case["n"], case["q"], case["p"]
    a, b = ("East", "North") if swap else ("North", "East")
    if alt:
        return f"Pick a plan for a temporary in-memory SQLite table. We expect {q} executions of SELECT sum(v) FROM events WHERE k=1. The predicate selects {p}% of the {n} rows (round down). events(k,v) contains integers in mixed order and has no index. Choose {b} to create a non-covering index on k once and use it for all reads, or {a} to scan each time. Minimize total SQLite VM instructions, counting index construction. Return only North or East."
    return f"SQLite task: events(k INTEGER, v INTEGER) has {n} rows in memory, in shuffled order. There is no index. Exactly {p}% of rows (round down) match k=1. Execute SELECT sum(v) FROM events WHERE k=1 exactly {q} times. Minimize total SQLite virtual machine instructions.\n{a}: scan the table every time.\n{b}: build a non-covering index on k once, then use it every time. Include the cost of building it.\nAnswer North or East only."


def parse(text):
    if text.startswith("SQLite task:"):
        n, p, q = (int(re.search(k, text)[1]) for k in (r"has (\d+) rows", r"Exactly (\d+)%", r"exactly (\d+) times"))
    else:
        q, p, n = (
            int(re.search(k, text)[1]) for k in (r"expect (\d+) executions", r"selects (\d+)%", r"of the (\d+) rows")
        )
    return n, q, p


def bank(groups):
    out = {"practice": [], "audit": []}
    for role in ["source", "matched", "separate", "audit"]:
        for alt in [False, True] if role == "audit" else [False]:
            for w in groups[role]:
                for swap in (False, True):
                    t = prompt(w, swap, alt)
                    require(parse(t) == (w["n"], w["q"], w["p"]), "render")
                    out["audit" if role == "audit" else "practice"].append({"id": digest(t), "prompt": t})
    return out


def plan(rows, q, index, step=100):
    db = sqlite3.connect(":memory:")
    ticks = 0

    def progress():
        nonlocal ticks
        ticks += 1
        return 0

    try:
        db.execute("PRAGMA automatic_index=OFF")
        db.execute("CREATE TABLE events(k INTEGER,v INTEGER)")
        db.executemany("INSERT INTO events VALUES (?,?)", rows)
        db.commit()
        sql = "SELECT sum(v) FROM events " + ("INDEXED BY ix" if index else "NOT INDEXED") + " WHERE k=1"
        db.set_progress_handler(progress, step)
        if index:
            db.execute("CREATE INDEX ix ON events(k)")
        built = ticks
        answers = [db.execute(sql).fetchone()[0] for _ in range(q)]
        db.set_progress_handler(None, 0)
        explain = db.execute("EXPLAIN QUERY PLAN " + sql).fetchall()
        require(
            len(explain) == 1 and ("USING INDEX ix" if index else "SCAN events") in explain[0][3], "unexpected plan"
        )
        require(ticks > built and (not index or built > 0), "zero counts")
        return ticks, built, answers
    finally:
        db.close()


def costs(w, repeat=False):
    n, q, p = w["n"], w["q"], w["p"]
    m = n * p // 100
    rows = [(int(i < m), 1 + (i * 71) % 103) for i in range(n)]
    random.Random(w["seed"]).shuffle(rows)
    expected = sum(1 + (i * 71) % 103 for i in range(m))
    out = []
    for idx in [False, True]:
        t, b, a = plan(rows, q, idx)
        require(a == [expected] * q, "incorrect response")
        out.append(t)
        if repeat:
            require(plan(rows, q, idx) == (t, b, a), "tick drift")
    return [*out, b, expected]


def build(root):
    for mode, group in draw().items():
        p = root / mode
        p.mkdir(exist_ok=False)
        data = bank(group)
        write_json(p / "tasks.json", group)
        write_json(p / "bank.json", data)
        write_json(
            root / (mode + "-info.json"),
            {"bank": digest(data), "hashes": {"tasks": digest(group)}, "sqlite": sqlite3.sqlite_version},
        )


if __name__ == "__main__":
    build(Path(sys.argv[1]))
