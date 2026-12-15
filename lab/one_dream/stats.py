"""Portable whole-task comparisons of sparse feedback arms. See PROTOCOL.md."""

import numpy as np

from lab.farm_voice import stats as base
from lab.voice_transfer.prepare import require

ARMS = ("rate", "random", "runner", "single", "gap", "inverted", "crop", "late", "raw_mlp")


def record(t):
    outcomes = t["outcomes"]
    n = len(outcomes)
    scores = t["scores"]
    require(n > 0 and n == len(t["crops"]) and sorted(set(t["crops"])) == t["crops"], "actions")
    require(set(scores) == set(ARMS) and all(len(x) == n and np.isfinite(x).all() for x in scores.values()), "scores")
    require(
        all(
            o["status"] == "completed"
            and np.isfinite(o["score"])
            and type(o["profit"]) is int
            and type(o["success"]) is bool
            for o in outcomes
        ),
        "grades",
    )
    obj = {k: [o[k] for o in outcomes] for k in ["score", "profit", "success"]}
    return {
        **obj,
        "id": t["id"],
        "crops": t["crops"],
        "choice": {a: base._argmax(scores[a]) for a in ARMS},
        "oracle": base._argmax(obj["score"]),
    }


def compare(rows):
    require(len(rows) == len({t["id"] for t in rows}) == 192, "coverage")
    out = {}
    for d, n in [(3, 64), (5, 128)]:
        block = sorted([record(t) for t in rows if t["difficulty"] == d], key=lambda t: t["id"])
        require(len(block) == n, "wrong difficulty")
        ix = np.random.default_rng(0).integers(0, n, (10000, n))
        pairs = [("random", b) for b in ARMS if b != "random"] + [
            ("gap", "single"),
            ("single", "rate"),
            ("runner", "rate"),
            ("late", "crop"),
        ]
        out[f"d{d}"] = {
            "n": n,
            "arms": {a: base._arm_table(block, a) for a in ARMS},
            "oracle": base._oracle_table(block),
            "contrasts": {a + "_minus_" + b: base._contrast(block, a, b, ix) for a, b in pairs},
        }
    return {
        "difficulties": out,
        "primary": out["d5"]["contrasts"]["random_minus_runner"]["score"],
        "draws": 10000,
        "seed": 0,
    }
