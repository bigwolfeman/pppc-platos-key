"""Fresh SQL jobs with no counterfactual wording in practice. See PROTOCOL.md."""

import sqlite3
import sys
from pathlib import Path

import numpy as np

from lab.decision_replay.scorer import digest, write_json
from lab.near_scope import build as old
from lab.query_voice import worlds
from lab.voice_transfer.prepare import require

HERE = Path(__file__).parent
VERBS = ("satisfy", "do not match", "meet the condition", "fail the condition", "match", "violate")


def draw():
    used = {
        (w["n"], w["q"], min(w["p"], 100 - w["p"]))
        for a in (worlds.draw(), old.prior.draw(), old.draw())
        for m in a.values()
        for g in m.values()
        for w in g
    }
    seed = 120000
    out = {}
    for mode, ns, rseed in [("smoke", 1, 20261301), ("trial", 32, 20261302)]:
        rng = np.random.default_rng(rseed)
        out[mode] = {}
        for role, size in [("practice", 48), ("audit", 16)]:
            rows = []
            while len(rows) < size * ns:
                n, q, p = int(rng.integers(3, 33)) * 100, int(rng.integers(3, 15)), int(rng.integers(2, 99))
                key = (n, q, min(p, 100 - p))
                if p == 50 or key in used:
                    continue
                used.add(key)
                seed += 1
                t = {"n": n, "q": q, "p": p, "seed": seed}
                if role == "practice":
                    t["style"] = int(rng.integers(2))
                rows.append(t)
            out[mode][role] = rows
    return out


def bank(tasks):
    result = {}
    for role, g in tasks.items():
        rows = []
        for t in g:
            for k in [t["style"]] if role == "practice" else range(6):
                for swap in (False, True):
                    s = worlds.prompt(t, swap).replace(" match k=1", f" {VERBS[k]} k=1")
                    n, q, p = worlds.parse(s)
                    require(
                        (n, q, p) == (t["n"], t["q"], t["p"])
                        and s.splitlines()[2].startswith("North:" if swap else "East:"),
                        "prompt drift",
                    )
                    rows.append({"id": digest(s), "prompt": s})
        result[role] = rows
    return result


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
