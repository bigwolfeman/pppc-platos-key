"""Audit already sealed decisions. No fitting or model calls. Preserve the original profit-gap endpoint."""

import gzip
import json
from pathlib import Path

import numpy as np

from lab.decision_replay.scorer import digest, write_json
from lab.farm_search import cohort
from lab.farm_search.run import filehash
from lab.farm_voice import actor
from lab.voice_transfer.prepare import read, require

HERE = Path(__file__).parent
RESULT = HERE.parents[0] / "experiments/results/2026-12-16-recurrent-history-sidecar"


def collect():
    folder = RESULT / "trial"
    receipt = read(folder / "receipt.json")
    require(all(filehash(folder / n) == h for n, h in receipt["files"].items()), "payload")
    choices = json.loads(gzip.decompress((folder / "decisions.json.gz").read_bytes()))
    require(digest(choices) == receipt["seal"], "seal")
    plan = read(HERE / "split.json")["trial"]
    module, game = cohort.pinned()
    bench = module.FarmBenchmark([0])
    rows = []
    it = iter(choices)
    for group, d in [("standard", 3), ("hard", 5)]:
        tasks = module.FarmBenchmark([s for s, h in plan[group]]).construct(d)
        for t, (_, h) in zip(tasks, plan[group], strict=True):
            v = cohort.farm.parse_prompt(game.build_prompt(t))
            (f,) = actor.build(v, False)
            z = next(it)
            require(
                t["task_id"] == z["id"]
                and z["d"] == group
                and digest(f) == z["fork"]
                and digest(v["available_crops"]) == h,
                "menu identity",
            )
            outcomes = [cohort.execute(bench, t, *actor.body(v, f, i)) for i in range(len(f["options"]))]
            rows.append(
                {
                    "id": t["task_id"],
                    "difficulty": d,
                    "history_steps": f["ix"],
                    "anchor": z["anchor"],
                    "picks": z["picks"],
                    "outcomes": outcomes,
                }
            )
    require(len(rows) == len(choices) == 384, "count")
    return rows


def report(rows):
    raw = json.loads(gzip.decompress((RESULT / "trial/result.json.gz").read_bytes()))["result"]
    out = {}
    for name, d in [("standard", 3), ("hard", 5)]:
        sub = [r for r in rows if r["difficulty"] == d]
        n = len(sub)
        arms = {}
        pay = {}
        for arm, record in raw["per_difficulty"][name]["arms"].items():
            played = [[r["outcomes"][r["picks"][f"{arm}/{s}"]] for r in sub] for s in range(3)]
            x = np.array([[z["profit"] for z in repeat] for repeat in played])
            pay[arm] = x
            anchor = np.array([r["outcomes"][r["anchor"]]["profit"] for r in sub])
            np.testing.assert_allclose((x - anchor).mean(1) / 1000, record["per_seed"], atol=1e-10)
            arms[arm] = {
                "profit_mean": float(x.mean()),
                "gain": float((x - anchor).mean()),
                "reference_by_seed": [sum(z["success"] for z in repeat) for repeat in played],
                "relative_score": float(np.mean([z["score"] for repeat in played for z in repeat])),
            }
        comparisons = {}
        for arm, x in pay.items():
            dif = (pay["trained_hidden"] - x).sum(0) / 3
            idx = np.random.default_rng(0).integers(0, n, (10000, n))
            comparisons[arm] = {
                "difference": float(dif.mean()),
                "ci": np.percentile(dif[idx].mean(1), [2.5, 97.5]).tolist(),
                "better": int(sum(dif > 0)),
                "worse": int(sum(dif < 0)),
                "tied": int(sum(dif == 0)),
            }
        ref = raw["contrasts"][name]["trained_vs_random_hidden (MAIN on hard)"]
        np.testing.assert_allclose(comparisons["random_hidden"]["ci"], np.array([ref["lo"], ref["hi"]]) * 1000)
        out[name] = {
            "n": n,
            "arms": arms,
            "versus": comparisons,
            "empty_history": sum(r["history_steps"] == 0 for r in sub),
        }
    return out


if __name__ == "__main__":
    rows = collect()
    r = report(rows)
    print("verified", sum(len(t["outcomes"]) for t in rows))
    print(r["hard"])
    write_json(RESULT / "replay.json", r)
    (RESULT / "rows.json.gz").write_bytes(gzip.compress(json.dumps(rows, sort_keys=True).encode(), mtime=0))
