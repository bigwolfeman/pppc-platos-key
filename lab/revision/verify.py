"""After export only: reconstruct rankings, join interventions to offline payoffs and summarize. See PROTOCOL.md."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

from .analysis import plan_index, summarize
from .decisions import decode, first_cash, ranks
from .run import compose, digest, fit, inputs, ranking, read, require, verify_files, write_json


def verify(root, full=False):
    first = inputs(root / "first.json", "first")
    later = inputs(root / "future.json", "future")
    exam = inputs(root / "examiner.json", "examiner")
    old = root / "audit"
    new = root / "future"
    meta = read(old / "manifest.json")
    contract = meta["contract"]
    for name in ("smoke", "audit", "future"):
        out = root / name
        info = read(out / "result.json")
        manifest = read(out / "manifest.json")
        require(
            manifest["contract"] == contract and manifest["mode"] == name and digest(manifest) == info["manifest"],
            "contract mismatch",
        )
        if full:
            verify_files(out, contract)
        else:
            from .run import sha, sources

            require(manifest["source"] == sources(), "changed source")
            for f, h in info["files"].items():
                if not f.endswith(".npy"):
                    require(sha(out / f) == h, "bad score file")
    mem = read(old / "memory.json")
    rows = read(old / "rows.json")
    fut = read(new / "rows.json")
    require(
        digest(mem) == read(old / "result.json")["memory"] == read(new / "result.json")["memory"],
        "wrong selected values",
    )
    require(read(new / "result.json")["future"] == digest(later) and meta["first"] == digest(first), "wrong streams")
    if full:
        key, n = fit(first["calibrate"], read(old / "calibration.json"), np.load(old / "bank.npy", allow_pickle=False))
        require(n == read(old / "result.json")["calibration_errors"], "wrong calibration labels")
        scored = deepcopy(rows)
        choices = ranking(first["audit"], scored, key, np.load(old / "states.npy", allow_pickle=False))
        require(choices == mem, "changed state selection")
        for oldrow, check in zip(rows, scored, strict=True):
            for method in ("state", "key"):
                np.testing.assert_allclose(oldrow["scores"][method], check["scores"][method], atol=1e-12, rtol=0)
    reconstructed = deepcopy(fut)
    compose(mem, reconstructed, later)
    require(reconstructed == fut, "future plan mismatch")
    joined = []
    for w, r, m, t, f, e in zip(first["audit"], rows, mem, later, fut, exam["audit"], strict=True):
        require(w["seed"] == r["seed"] == m["seed"] == t["seed"] == f["seed"] == e["world"]["seed"], "row mismatch")
        for a, b in zip(w["offers"], t["offers"], strict=True):
            require(a["day"] != b["day"] and {**a, "day": b["day"]} == b, "not a new date or changed crop")
        for season, rec, table in [(w, r, e["current"]), (t, f, e["future"])]:
            require(
                decode(rec["logs"]["prior"]) == rec["choices"] and decode(rec["logs"]["evidence"]) == rec["revised"],
                "actor mismatch",
            )
            for index in range(8):
                require(first_cash(season, [index // 4, index // 2 % 2, index % 2]) == table[index], "payoff mismatch")
        scores, picks = ranks(w, r["logs"], r["scores"]["key"], r["scores"]["state"], r["review"])
        require(picks == r["picks"] == {k: v[0] for k, v in m["write"].items()}, "ranking mismatch")
        for k, v in scores.items():
            np.testing.assert_allclose(v, r["scores"][k], atol=1e-12, rtol=0)
        require(first_cash(w, r["choices"]) == e["current"][plan_index(r["choices"])], "observed cash mismatch")
        joined.append(
            {
                **{k: r[k] for k in ("seed", "choices", "revised", "picks")},
                "current": e["current"],
                "future": e["future"],
                "next_raw": f["choices"],
                "next_corrected": f["revised"],
            }
        )
    require(len(joined) == 128, "incomplete audit")
    result = summarize(joined)
    result["ties"] = {k: sum(r["scores"][k].count(max(r["scores"][k])) > 1 for r in rows) for k in rows[0]["picks"]}
    return joined, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    joined, result = verify(args.root, args.full)
    if args.full:
        write_json(args.root / "joined.json", joined)
        write_json(args.root / "analysis.json", result)
    else:
        require(
            joined == read(args.root / "joined.json") and result == read(args.root / "analysis.json"),
            "different analysis",
        )
    print("verified", len(joined), result["comparisons"])
