"""Hydra stages: train -> prepare -> read -> grade. No grader access required by read."""

import hashlib
import os
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf

from lab.decision_replay.scorer import digest, write_json
from lab.voice_transfer.prepare import read, require

from . import cohort, policy, stats
from .cohort import ROOT

STAGES = ("train", "prepare", "read", "grade")


def filehash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def train(out, smoke):
    tasks, visible = cohort.make(["smoke3"] if smoke else ["practice"])
    n = 1 if smoke else 16
    if smoke:
        tasks, visible = tasks[:2], visible[:2]
    bench = cohort.pinned()[0].FarmBenchmark([0])
    pairs, log = policy.branches(visible, lambda i, s, p: cohort.execute(bench, tasks[i], s, p))
    calls = sum(len(r["actions"]) for r in log)
    require(0 < calls <= len(visible) * 4 * 3 * 8, "fork budget")
    curves = {}
    weights = {}
    p0 = [x for x in pairs if x[0] < n]
    weights["early"], curves["early"] = policy.fit(p0, "learned")
    static, curves["early_static"] = policy.fit(p0, "static")
    check = policy.prequential([x for x in pairs if x[0] >= n], weights["early"], static)
    for arm in ["learned", "inverted", "shuffled", "static"]:
        weights[arm], curves[arm] = policy.fit(pairs, arm)
    weights["fixed"] = {k: (np.ones_like(v) if k == "sd" else np.zeros_like(v)) for k, v in weights["learned"].items()}
    payload = out / "weights"
    payload.mkdir()
    hashes = {}
    for name, w in weights.items():
        path = payload / (name + ".npz")
        np.savez(path, **w)
        restored = policy.restore(path)
        require(all(np.array_equal(v, restored[k]) for k, v in w.items()), "checkpoint mismatch")
        for v in visible[:1]:
            a, b = [policy.propose(v, x, name) for x in [w, restored]]
            require(a["hashes"] == b["hashes"], "resume")
        hashes[name] = filehash(path)
    write_json(out / "forks.json", log)
    write_json(out / "losses.json", curves)
    write_json(out / "prequential.json", check)
    return {
        "calls": calls,
        "decisions": len(log),
        "comparisons": len(pairs),
        "early_comparisons": len(p0),
        "weights": hashes,
        "scalars": sum(v.size for v in weights["learned"].values()),
        "loss": [curves["learned"][i] for i in [0, -1]],
    }


def prepare(out, smoke):
    tasks, public = cohort.make(["smoke3", "smoke5"] if smoke else ["standard", "hard"])
    if smoke:
        tasks, public = tasks[2:], public[2:]
    write_json(out / "private.json", tasks)
    write_json(out / "public.json", public)
    return {"n": len(tasks), "public": digest(public), "private": digest(tasks)}


def choose(out, visible, weights, deadline):
    require(set(weights) == set(stats.ARMS), "arms")
    proposals = []
    for i, v in enumerate(visible):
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
            "exposure",
        )
        order = stats.ARMS[i % len(stats.ARMS) :] + stats.ARMS[: i % len(stats.ARMS)]
        arms = {a: policy.propose(v, weights[a], a, deadline) for a in order}
        proposals.append({"id": v["task_id"], "arms": arms})
    write_json(out / "proposals.json", proposals)
    return {
        "n": len(proposals),
        "seal": digest(proposals),
        "max_seconds": max(a["seconds"] for r in proposals for a in r["arms"].values()),
    }


def grade(out, tasks, proposals, smoke):
    bench = cohort.pinned()[0].FarmBenchmark([0])
    rows = []
    for t, r in zip(tasks, proposals, strict=True):
        require(t["task_id"] == r["id"] and set(r["arms"]) == set(stats.ARMS), "wrong test task")
        arms = {}
        for name, a in r["arms"].items():
            require(
                len(a["hashes"]) == len(a["cash"]) == 4
                and a["head"] == np.argmax(a["cash"])
                and a["profit"] == max(a["cash"])
                and policy.sha(a["body"]) == a["hashes"][a["head"]]
                and a["unique"] == len(set(a["hashes"])),
                "proposal drift",
            )
            result = cohort.execute(bench, t, a["body"], a["profit"])
            arms[name] = {
                **result,
                "plan": policy.sha(a["body"]),
                "unique": a["unique"],
                "seconds": a["seconds"],
                "proposals": 4,
            }
        rows.append({"id": r["id"], "difficulty": t["difficulty"], "arms": arms})
    write_json(out / "rows.json", rows)
    if not smoke:
        summary = stats.compare(rows)
        write_json(out / "result.json", summary)
    return {"completed": len(rows) * len(stats.ARMS), "tasks": len(rows)}


def run(cfg):
    st = time.monotonic()
    smoke = cfg.mode == "smoke"
    stage = cfg.stage
    root = Path(cfg.root).resolve() / cfg.mode
    require(cfg.mode in ("smoke", "trial") and stage in STAGES, "invalid mode")
    config = OmegaConf.to_container(cfg, resolve=True)
    import yaml

    defaults = yaml.safe_load((ROOT / "configs/farm_search.yaml").read_text())
    defaults.pop("hydra")
    defaults.update(root=cfg.root, mode=cfg.mode, stage=stage)
    require(config == defaults and cfg.wandb.mode == "disabled" and os.environ["OMP_NUM_THREADS"] == "1", "config")
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(not subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT), "dirty code")
    if not smoke:
        gate = read(root.parent / "smoke/grade/receipt.json")
        require(gate["git"] == git and gate["passed"] and gate["result"]["completed"] == 36, "missing smoke")
    out = root / stage
    out.mkdir(exist_ok=False, parents=True)
    prior = {}
    prev = None
    for k in STAGES[: STAGES.index(stage)]:
        r = read(root / k / "receipt.json")
        require(
            r["passed"]
            and r["git"] == git
            and r["previous"] == prev
            and r["config"]["mode"] == cfg.mode
            and r["config"]["stage"] == k,
            "receipt chain",
        )
        prior[k] = r["result"]
        prev = digest(r)
    if prev:
        require(prev == os.environ["PRIOR"], "external seal")
    if stage == "train":
        result = train(out, smoke)
    elif stage == "prepare":
        result = prepare(out, smoke)
    elif stage == "read":
        visible = read(root / "prepare/public.json")
        require(digest(visible) == prior["prepare"]["public"], "input mismatch")
        weights = {}
        for name, h in prior["train"]["weights"].items():
            path = root / "train/weights" / (name + ".npz")
            require(filehash(path) == h, "weight mismatch")
            weights[name] = policy.restore(path)
        result = choose(out, visible, weights, cfg.seconds_per_plan)
    else:
        proposals = read(root / "read/proposals.json")
        tasks = read(root / "prepare/private.json")
        require(
            digest(proposals) == prior["read"]["seal"] and digest(tasks) == prior["prepare"]["private"],
            "unsealed grade",
        )
        result = grade(out, tasks, proposals, smoke)
    receipt = {
        "passed": True,
        "config": config,
        "git": git,
        "previous": prev,
        "seconds": time.monotonic() - st,
        "result": result,
        "pin": cohort.farm.PIN,
        "versions": {k: version(k) for k in ["torch", "numpy", "hydra-core"]},
        "files": {str(f.relative_to(out)): filehash(f) for f in out.rglob("*") if f.is_file()},
    }
    write_json(out / "receipt.json", receipt)
    print(cfg.mode, stage, result, round(receipt["seconds"], 3), digest(receipt), flush=True)


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="farm_search")
def main(cfg):
    run(cfg)


if __name__ == "__main__":
    main()
