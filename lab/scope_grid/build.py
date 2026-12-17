"""Controlled use of the old policy or return-trained correction. See PROTOCOL.md."""

import re
import sqlite3
import sys
from pathlib import Path

import numpy as np

from lab.decision_replay.scorer import digest, write_json
from lab.return_gate import build as prior
from lab.voice_transfer.prepare import require

HERE = Path(__file__).parent
VERBS = ("match", "violate", "satisfy", "do not match", "fulfill", "do not satisfy")


def draw():
    used = {
        (w["n"], w["q"], min(w["p"], 100 - w["p"]))
        for prev in (prior.worlds.draw(), prior.old.prior.draw(), prior.old.draw(), prior.draw())
        for g in prev.values()
        for v in g.values()
        for w in v
    }
    seed = 160000
    out = {}
    for mode, s in [("smoke", 20261304), ("trial", 20261305)]:
        out[mode] = {}
        rnd = np.random.default_rng(s)
        for role, count in [("practice", 2), ("audit", 12 if mode == "smoke" else 384)]:
            data = []
            while len(data) < count:
                n, q, p = int(rnd.integers(3, 33)) * 100, int(rnd.integers(3, 15)), int(rnd.integers(2, 50))
                k = n, q, p
                if k in used:
                    continue
                used.add(k)
                seed += 1
                data.append({"n": n, "q": q, "p": p if len(data) % 2 == 0 else 100 - p, "seed": seed})
            out[mode][role] = data
    return out


def prompt(t, verb, reorder, swap):
    txt = prior.worlds.prompt(t, swap).replace(" match k=1.", f" {verb} k=1.")
    if reorder:
        a = txt.index("Exactly ")
        b = txt.index("Execute ")
        c = txt.index("Minimize ")
        txt = txt[:a] + txt[b:c] + txt[a:b] + txt[c:]
    return txt


def decode(s):
    n, q, p = prior.worlds.parse(s)
    verb = re.search(r"\(round down\) (.*?) k=1\.", s)[1]
    return n, q, p if verb in ("match", "satisfy", "fulfill") else 100 - p, verb in ("satisfy", "do not match")


def bank(tasks):
    out = {}
    for role, cases in tasks.items():
        rows = []
        for t in cases:
            for layout in (False, True):
                for j, v in enumerate(VERBS):
                    for swap in (False, True):
                        text = prompt(t, v, layout, swap)
                        require(
                            decode(text) == (t["n"], t["q"], t["p"] if not j % 2 else 100 - t["p"], j in (2, 3)),
                            "semantic drift",
                        )
                        rows.append({"id": digest(text), "prompt": text})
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
