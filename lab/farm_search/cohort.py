"""Preallocate catalogs without checking profitability. Only this file and the grader handle examiner tasks."""

import json
import random
import subprocess
from pathlib import Path

from lab.decision_replay.scorer import digest
from lab.field_views import farm
from lab.voice_transfer.prepare import read, require

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
BLOCKS = [
    ("smoke3", 3, 801000, 4),
    ("smoke5", 5, 802000, 4),
    ("practice", 3, 803000, 64),
    ("standard", 3, 804000, 64),
    ("hard", 5, 805000, 128),
]


def pinned():
    farm._upstream()
    require(not subprocess.check_output(["git", "-C", str(farm.UPSTREAM), "status", "--porcelain"]), "unclean upstream")
    return farm._modules()[:2]


def allocate():
    official = read(ROOT / "ignored/experiment-artifacts/field-cb785bc/official.json")
    require(digest(official) == read(ROOT / "lab/field_views/lock.json")["manifest"], "prior manifest")
    used = {
        tuple(sorted(r["task"]["available_crops"]))
        for r in official["training"] + official["holdout"]
        if r["game"] == "farm"
    }
    names = list(read(farm.UPSTREAM / "benches/farm/crop_data.json"))

    def key(s, d):
        return tuple(sorted(random.Random(s).sample(names, 2 * d + 2)))

    for start, end in [(41000, 42002), (51000, 54000), (900000, 900200), (950000, 951001)]:
        for s in range(start, end):
            used.update(key(s, d) for d in (3, 5))
    plan = {}
    for name, d, a, n in BLOCKS:
        tasks = []
        for s in range(a, a + 2 * n):
            k = key(s, d)
            if k in used:
                continue
            used.add(k)
            tasks.append([s, d, digest(k)])
            if len(tasks) == n:
                break
        require(len(tasks) == n, "allocation")
        plan[name] = tasks
    return plan


def make(blocks):
    bench, game = pinned()
    plan = allocate()
    require(plan == read(HERE / "split.json"), "changed cohort")
    tasks = []
    visible = []
    for name in blocks:
        seeds, dims, keys = zip(*plan[name], strict=True)
        block = bench.FarmBenchmark(seeds).construct(dims[0])
        require(len(block) == len(seeds), "count")
        for t, k in zip(block, keys, strict=True):
            v = farm.parse_prompt(game.build_prompt(t))
            require(digest(sorted(v["available_crops"])) == k, "catalog")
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
                "privileged fields",
            )
            tasks.append(t)
            visible.append(v)
    return tasks, visible


class Plan:
    def __init__(self, body):
        self.body = body
        self.n = 0

    def act(self, prompt):
        self.n += 1
        require(farm.parse_prompt(prompt)["task_id"] == json.loads(self.body)["task_id"], "task mismatch")
        return self.body


def execute(bench, task, body, profit):
    actor = Plan(body)
    (result,) = bench.play([task], actor)
    e = result.evaluation
    require(
        actor.n == 1 and e.execution_status.value == "completed" and e.metrics["raw_score"] == profit,
        "invalid execution or wrong public cash",
    )
    return {"score": float(e.score), "profit": profit, "success": bool(e.success), "status": e.execution_status.value}
