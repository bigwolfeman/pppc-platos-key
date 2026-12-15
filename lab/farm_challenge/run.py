"""Sealed arithmetic comparator with no adaptation on the challenge. See PROTOCOL.md."""

import os
import random
import subprocess
import time
from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf

from lab.decision_replay.scorer import digest, write_json
from lab.farm_search import cohort, policy, stats
from lab.farm_search.run import filehash
from lab.voice_transfer.prepare import read, require

HERE = Path(__file__).parent
OLD = cohort.ROOT / "lab/experiments/results/2026-12-15-farm-proposal-construction"
ARMS = ("fixed", "learned", "static", "expert")
N = {3: 64, 5: 128, 6: 64}
STAGES = ("prepare", "read", "grade")


def allocate():
    crops = list(read(cohort.farm.UPSTREAM / "benches/farm/crop_data.json"))

    def key(d, s):
        return digest(sorted(random.Random(s).sample(crops, 2 * d + 2)))

    used = {k for group in read(cohort.HERE / "split.json").values() for _, _, k in group}
    manifest = read(cohort.ROOT / "ignored/experiment-artifacts/field-cb785bc/official.json")
    require(digest(manifest) == read(cohort.ROOT / "lab/field_views/lock.json")["manifest"], "manifest")
    used.update(
        digest(sorted(t["task"]["available_crops"]))
        for t in manifest["training"] + manifest["holdout"]
        if t["game"] == "farm"
    )
    for start, end in [(41000, 42002), (51000, 54000), (900000, 900200), (950000, 951001)]:
        for s in range(start, end):
            used.update(key(d, s) for d in (3, 5))
    blocks = {}
    for mode, start in [("smoke", 806000), ("trial", 809000)]:
        blocks[mode] = {}
        for j, d in enumerate(N):
            n = 2 if mode == "smoke" else N[d]
            seq = []
            first = start + 1000 * j
            for s in range(first, first + 3 * n):
                k = key(d, s)
                if k not in used:
                    used.add(k)
                    seq.append([s, k])
                if len(seq) == n:
                    break
            require(len(seq) == n, "split size")
            blocks[mode][str(d)] = seq
    return blocks


def prepare(path, mode):
    bench, game = cohort.pinned()
    blocks = allocate()
    require(blocks == read(HERE / "split.json"), "allocation drift")
    pub = []
    private = []
    for d, seq in blocks[mode].items():
        seeds, keys = zip(*seq, strict=True)
        tasks = bench.FarmBenchmark(seeds).construct(int(d))
        for t, k in zip(tasks, keys, strict=True):
            x = cohort.farm.parse_prompt(game.build_prompt(t))
            require(digest(sorted(x["available_crops"])) == k, "split")
            pub.append(x)
            private.append(t)
    write_json(path / "public.json", pub)
    write_json(path / "private.json", private)
    return {"n": len(pub), "public": digest(pub), "private": digest(private)}


def expert_plan(v):
    from .expert import adjust

    start = time.process_time()
    plans = []
    profits = []
    for h in policy.HEADS:
        plan, profit, _ = policy.rollout(v, h, adjust=lambda x, h=h: adjust(h, x))
        plans.append(policy.encode(plan))
        profits.append(profit)
    best = int(np.argmax(profits))
    elapsed = time.process_time() - start
    return {
        "body": plans[best],
        "head": best,
        "profit": profits[best],
        "cash": profits,
        "hashes": list(map(policy.sha, plans)),
        "unique": len(set(plans)),
        "seconds": elapsed,
    }


def restore():
    hashes = read(OLD / "receipts/trial-train.json")["result"]["weights"]
    w = {}
    for arm in ARMS[:-1]:
        src = OLD / "weights" / (arm + ".npz")
        require(filehash(src) == hashes[arm], "not the original checkpoint")
        w[arm] = policy.restore(src)
    return w


def select(path, pub):
    w = restore()
    plans = []
    for i, v in enumerate(pub):
        require(
            set(v)
            == {
                "task_id",
                "difficulty",
                "initial_money",
                "farmland_count",
                "duration_days",
                "available_crops",
                "crop_catalog",
                "rules",
            },
            "unexpected field",
        )
        order = ARMS[i % 4 :] + ARMS[: i % 4]
        arms = {a: expert_plan(v) if a == "expert" else policy.propose(v, w[a], a) for a in order}
        for a in arms.values():
            require(
                len(a["cash"]) == len(a["hashes"]) == 4
                and a["head"] == int(np.argmax(a["cash"]))
                and a["profit"] == max(a["cash"])
                and policy.sha(a["body"]) == a["hashes"][a["head"]]
                and a["seconds"] <= 1,
                "invalid proposal",
            )
        plans.append({"id": v["task_id"], "arms": arms})
    write_json(path / "proposals.json", plans)
    return {"n": len(plans), "seal": digest(plans)}


def summarize(rows):
    require(len(rows) == len({r["id"] for r in rows}) == sum(N.values()), "coverage")
    out = {}
    for d, n in N.items():
        sub = sorted([r for r in rows if r["difficulty"] == d], key=lambda r: r["id"])
        require(len(sub) == n, "size")
        idx = np.random.default_rng(0).integers(0, n, (10000, n))
        z = np.array([r["arms"]["learned"]["profit"] - r["old_ceiling"] for r in sub])
        out["d" + str(d)] = {
            "arms": {a: stats._arm_table(sub, a) for a in ARMS},
            "contrasts": {b: stats._contrast(sub, "learned", b, idx) for b in ["expert", "fixed", "static"]},
            "old_pair": {
                "predicted_mean": float(np.mean([r["old_ceiling"] for r in sub])),
                "higher": int(sum(z > 0)),
                "lower": int(sum(z < 0)),
                "equal": int(sum(z == 0)),
            },
        }
    return out


def grade(path, plans, tasks, mode):
    bench = cohort.pinned()[0].FarmBenchmark([0])
    rows = []
    for t, r in zip(tasks, plans, strict=True):
        require(t["task_id"] == r["id"] and set(r["arms"]) == set(ARMS), "identity")
        arms = {}
        seen = {}
        for a, m in r["arms"].items():
            h = policy.sha(m["body"])
            y = cohort.execute(bench, t, m["body"], m["profit"])
            require(seen.setdefault(h, y) == y, "nonrepeatable")
            arms[a] = {**y, "plan": h, "unique": m["unique"], "proposals": 4, "seconds": m["seconds"]}
        rows.append(
            {
                "id": r["id"],
                "difficulty": t["difficulty"],
                "arms": arms,
                "old_ceiling": max(r["arms"]["fixed"]["cash"][:2]),
            }
        )
    write_json(path / "rows.json", rows)
    if mode == "trial":
        write_json(path / "result.json", summarize(rows))
    return {"completed": 4 * len(rows)}


@hydra.main(version_base="1.3", config_path=str(cohort.ROOT / "configs"), config_name="farm_challenge")
def main(cfg):
    start = time.monotonic()
    root = Path(cfg.root) / cfg.mode
    stage = cfg.stage
    out = root / stage
    require(
        stage in STAGES
        and cfg.mode in ("smoke", "trial")
        and cfg.seed == 0
        and cfg.wandb.mode == "disabled"
        and os.environ["OMP_NUM_THREADS"] == "1",
        "settings",
    )
    require(not subprocess.check_output(["git", "status", "--porcelain"]), "dirty tree")
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if cfg.mode == "trial":
        gate = read(root.parent / "smoke/grade/receipt.json")
        require(gate["git"] == git and gate["result"]["completed"] == 24 and gate["passed"], "smoke")
    prev = None
    past = {}
    out.mkdir(parents=True, exist_ok=False)
    for k in STAGES[: STAGES.index(stage)]:
        r = read(root / k / "receipt.json")
        require(
            r["passed"]
            and r["previous"] == prev
            and r["git"] == git
            and r["config"]["stage"] == k
            and r["config"]["mode"] == cfg.mode,
            "broken chain",
        )
        prev = digest(r)
        past[k] = r["result"]
    if prev:
        require(prev == os.environ["PRIOR"], "unsealed")
    if stage == "prepare":
        result = prepare(out, cfg.mode)
    elif stage == "read":
        visible = read(root / "prepare/public.json")
        require(digest(visible) == past["prepare"]["public"], "public role")
        result = select(out, visible)
    else:
        plans = read(root / "read/proposals.json")
        tasks = read(root / "prepare/private.json")
        require(
            digest(tasks) == past["prepare"]["private"] and digest(plans) == past["read"]["seal"], "changed sealed data"
        )
        result = grade(out, plans, tasks, cfg.mode)
    record = {
        "passed": True,
        "git": git,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "seconds": time.monotonic() - start,
        "pin": cohort.farm.PIN,
        "previous": prev,
        "result": result,
        "files": {p.name: filehash(p) for p in out.glob("*.json")},
    }
    write_json(out / "receipt.json", record)
    print(cfg.mode, stage, result, round(record["seconds"], 3), digest(record))


if __name__ == "__main__":
    main()
