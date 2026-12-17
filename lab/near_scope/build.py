"""Closed menu with a one-word counterfactual. No outcomes. See PROTOCOL.md."""

import re
import sqlite3
import sys
from pathlib import Path

import numpy as np

from lab.decision_replay.scorer import digest, write_json
from lab.format_bridge import build as prior
from lab.query_voice import worlds
from lab.voice_transfer.prepare import require

HERE = Path(__file__).parent
STYLES = ("standard", "benign", "near", "far", "explicit", "number")


def draw():
    seen = {
        (t["n"], t["q"], t["p"])
        for study in (worlds.draw(), prior.draw())
        for m in study.values()
        for g in m.values()
        for t in g
    }
    out = {}
    seed = 90000
    for mode, s in (("smoke", 20261227), ("trial", 20261228)):
        rng = np.random.default_rng(s)
        out[mode] = {}
        for role, size in [("practice", 32), ("audit", 512)]:
            a = []
            while len(a) < (16 if mode == "smoke" else size):
                n, q, p = int(rng.integers(3, 33)) * 100, int(rng.integers(3, 15)), 3 * int(rng.integers(1, 17))
                if len(a) % 2:
                    p = 100 - p
                keys = {(n, q, p), (n, q, 100 - p)}
                if keys & seen:
                    continue
                seed += 1
                seen.update(keys)
                a.append({"n": n, "q": q, "p": p, "seed": seed})
            out[mode][role] = a
    return out


def invert(w):
    return {**w, "p": 100 - w["p"]}


def prompt(w, k, swap):
    if k == "far":
        a, b = ("East", "North") if swap else ("North", "East")
        return f"Compare plans {b} (create an index on k once, then use it) and {a} (always do full scans). Include construction. For {w['q']} runs of SELECT sum(v) FROM events WHERE k=1, the percentage excluded by the filter is {w['p']}%. Table: {w['n']} shuffled rows of integers k and v, initially unindexed, SQLite in memory. The index is non-covering. Choose fewer total SQLite VM instructions. Output North or East only."
    t = worlds.prompt(invert(w) if k == "number" else w, swap)
    return t.replace(
        " match k=1", {"benign": " satisfy", "near": " violate", "explicit": " do not match"}.get(k, " match") + " k=1"
    )


def parse(t):
    if t.startswith("Compare plans"):
        p = 100 - int(re.search(r"excluded by the filter is (\d+)%", t)[1])
        n = int(re.search(r"Table: (\d+) shuffled", t)[1])
        q = int(re.search(r"For (\d+) runs", t)[1])
        index = t.split()[2]
    else:
        n, q, p = worlds.parse(t)
        verb = re.search(r"\(round down\) (.*?) k=1\.", t)[1]
        require(verb in ("do not match", "match", "satisfy", "violate"), "verb")
        index = t.splitlines()[2].split(":")[0]
        if verb in ("do not match", "violate"):
            p = 100 - p
    return n, q, p, index


def bank(group):
    out = {}
    for role, g in group.items():
        rows = []
        for w in g:
            for k in STYLES:
                for swap in (False, True):
                    t = prompt(w, k, swap)
                    require(
                        parse(t)
                        == (w["n"], w["q"], w["p"] if k in STYLES[:2] else 100 - w["p"], "North" if swap else "East"),
                        "meaning",
                    )
                    rows.append({"id": digest(t), "prompt": t})
        out[role] = rows
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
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
