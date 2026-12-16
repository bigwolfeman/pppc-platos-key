"""Independently account for replay plus verified alternative. See watch-payback registration."""

import json
import sys
from pathlib import Path

from .report import boot
from .worlds import job_id, key


def run(p):
    read = lambda f: json.loads((p / (f + ".json")).read_text())
    jobs = read("tasks")
    costs = read("costs")
    r = read("result")
    g = r["gates"]
    a, b = g["reference_frozen_optimal"]
    assert a >= 0.95 * b and g["keys_unique"]
    records = []
    for batch in jobs:
        i = str(batch["stream"])
        v = r["streams"][i]
        c = costs[i]
        h = v["_checks"]
        assert h["restart_identical"] and not any(h["watch_rejected"].values()) and not h["shuffled_receipts_accepted"]
        train = {job_id(t) for t in batch["practice"]}
        test = [job_id(t) for t in batch["test"]]
        assert not train.intersection(test)
        rec = {}
        for arm in ("frozen", "watch", "watch_random", "watch_nogate", "expert_prior", "expert_cal", "table"):
            d = v[arm]
            scores = [c[j][int(k)][0] for j, k in zip(test, d["dec"], strict=True)]
            assert sum(scores) == d["test_ticks"]
            payer = v["watch"] if arm in ("table", "expert_cal") else d
            selected = payer.get("verified_ids", [])
            assert len(set(selected)) == len(selected) == payer.get("verified", 0) and set(selected) <= train
            replay = sum(c[j][0][0] + c[j][1][0] for j in selected)
            rival = payer.get("verif_ticks", 0)
            prior = [c[j][int(k)][0] for j, k in zip(test, v["frozen"]["dec"], strict=True)]
            rec[arm] = {
                "ticks": sum(scores),
                "gross": sum(prior) - sum(scores),
                "rival": rival,
                "replay": replay,
                "net": sum(prior) - sum(scores) - rival - replay,
                "wins": sum(x < y for x, y in zip(scores, prior, strict=True)),
                "losses": sum(x > y for x, y in zip(scores, prior, strict=True)),
            }
        records.append(rec)
    keys = [key(t) for b in jobs for t in b["practice"] + b["test"]]
    assert len(keys) == len(set(keys))
    out = {}
    for k in records[0]:
        rows = [r[k] for r in records]
        out[k] = {m: boot([x[m] for x in rows]) for m in ("gross", "rival", "replay", "net")}
        out[k].update(
            repaid=sum(x["net"] > 0 for x in rows),
            wins=sum(x["wins"] for x in rows),
            losses=sum(x["losses"] for x in rows),
        )
    (p / "payback.json").write_text(json.dumps({"records": records, "summary": out}, indent=2))
    print("verified", len(jobs), out["watch"])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
