"""One interpreter per role. Select all six pairs before executing or teaching any of them. See PROTOCOL.md."""

import json
import os
import subprocess
import time
from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf

from lab.decision_replay.scorer import digest, write_json
from lab.farm_search import cohort
from lab.farm_search.engine import rollout
from lab.farm_search.policy import encode
from lab.farm_search.run import filehash
from lab.farm_voice import actor
from lab.voice_transfer.prepare import read, require

from . import data, policy, stats

STAGES = ("prepare", "practice", "choose", "grade")
ROOT = cohort.ROOT


def public(game, task):
    return cohort.farm.parse_prompt(game.build_prompt(task))


def event(v):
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
        "unexpected features",
    )
    (f,) = actor.build(v, False)
    opts = f["options"]
    features = np.array([o["features"] for o in opts])
    anchor = int(np.argmax([o["prior"] for o in opts]))
    return f, features, anchor


def verify(bench, t, v, f, j, anchor):
    body, profit = actor.body(v, f, j)
    if j == anchor:
        original, cash, _ = rollout(v, 1)
        require(body == encode(original) and profit == cash, "anchor not identical")
    return cohort.execute(bench, t, body, profit), digest(body)


def uniform(menus, anchors, s, e):
    rng = np.random.default_rng(np.random.SeedSequence([s, e, 0]))
    nom = int(np.random.default_rng(np.random.SeedSequence([s, e, 2])).integers(len(menus)))
    opts = [(t, j) for t, x in enumerate(menus) for j in range(len(x)) if j != anchors[t]]
    return next(opts[i] for i in rng.permutation(len(opts)) if opts[i][0] == nom)


def route(agents, menus, anchors, stream, e):
    start = time.process_time()
    ref = uniform(menus, anchors, stream, e)
    baseline = time.process_time() - start
    selection = {}
    timing = {}
    for arm, agent in agents.items():
        start = time.process_time()
        i, j, info = agent.choose(menus, anchors, e, arm)
        timing[arm] = time.process_time() - start
        require(j != anchors[i] and 0 <= j < len(menus[i]), "bad pick")
        selection[arm] = {
            "task": i,
            "rival": j,
            "anchor": anchors[i],
            "menu": len(menus[i]),
            "vote": info["vote"],
            "spread": info["spread"],
            "leverage": info["leverage"],
        }
    require(
        (selection["uniform"]["task"], selection["uniform"]["rival"]) == ref and selection["rival"]["task"] == ref[0],
        "random pairing",
    )
    return selection, baseline, timing


def practice(
    root,
    tasks,
    small,
    *,
    arms=policy.ARMS,
    router=route,
    shared_key="direct_uniform",
    factory=lambda k, s: policy.Committee(s),
):
    module, game = cohort.pinned()
    bench = module.FarmBenchmark([0])
    n = 4 if small else 32
    streams = 1 if small else 24
    require(len(tasks) == n * 8 * streams, "wrong stream size")
    checkpoints = [4] if small else list(stats.CHECKPOINTS)
    readers = np.zeros((streams, len(checkpoints), len(arms), 17))
    logs = []
    calls = 0
    timer = {k: 0.0 for k in (*arms, shared_key, "verify", "update", *("update_" + k for k in arms))}
    with (root / "assignments.jsonl").open("x") as log:
        for s in range(streams):
            agents = {k: factory(k, s) for k in arms}
            for e in range(n):
                i = (s * n + e) * 8
                block = tasks[i : i + 8]
                require(all(b["stream"] == s for b in block), "order")
                ts = [b["task"] for b in block]
                v = [public(game, t) for t in ts]
                forks, menus, anchors = map(list, zip(*(event(q) for q in v), strict=True))
                sel, base, times = router(agents, menus, anchors, s, e)
                timer[shared_key] += base
                for k, z in times.items():
                    timer[k] += z
                rec = {"stream": s, "event": e, "worlds": [f["task"] for f in forks], "decisions": sel}
                # Append before this block's first outcome. Immutable digest carried in the feedback rows.
                log.write(json.dumps(rec, sort_keys=True, allow_nan=False) + "\n")
                log.flush()
                seal = digest(rec)
                cache = {}
                st = time.process_time()
                for t, j in sorted({(a["task"], a[key]) for a in sel.values() for key in ("anchor", "rival")}):
                    z, h = verify(bench, ts[t], v[t], forks[t], j, anchors[t])
                    cache[t, j] = (z["profit"], h)
                    calls += 1
                timer["verify"] += time.process_time() - st
                st = time.process_time()
                for arm, choice in sel.items():
                    t = choice["task"]
                    pair = [choice["anchor"], choice["rival"]]
                    reward = [cache[t, j][0] for j in pair]
                    started = time.process_time()
                    require(
                        agents[arm].teach(menus[t][pair], reward, e, verified=True) == 1 and agents[arm].count == e + 1,
                        "update count",
                    )
                    timer["update_" + arm] += time.process_time() - started
                    logs.append(
                        {
                            "stream": s,
                            "event": e,
                            "arm": arm,
                            "choices": seal,
                            "crops": [forks[t]["options"][j]["crop"] for j in pair],
                            "profits": reward,
                            "plans": [cache[t, j][1] for j in pair],
                        }
                    )
                timer["update"] += time.process_time() - st
                if e + 1 in checkpoints:
                    for j, k in enumerate(arms):
                        reader = agents[k].reader()
                        require(reader.count == e + 1, "reader count")
                        readers[s, checkpoints.index(e + 1), j] = reader.w
            if s % 6 == 5:
                print("practice streams", s + 1, flush=True)
    require(np.isfinite(readers).all() and calls <= 2 * len(logs), "finite/budget")
    np.save(root / "readers.npy", readers, allow_pickle=False)
    require(np.array_equal(readers, np.load(root / "readers.npy", allow_pickle=False)), "checkpoint mismatch")
    write_json(root / "feedback.json", logs)
    return {
        "timing_cpu_s": timer,
        "actual_plays": calls,
        "logical_plays_per_arm": 2 * streams * n,
        "streams": streams,
        "windows": n,
        "checkpoint_shape": list(readers.shape),
    }


def choose(root, questions, weights, small, *, arms=policy.ARMS):
    require(
        weights.shape == ((1, 1, 6, 17) if small else (24, 4, 6, 17)) and np.isfinite(weights).all(), "invalid readers"
    )
    frozen = []
    for q in questions:
        require(set(q) == {"stream", "public"}, "input")
        s = q["stream"]
        f, x, anchor = event(q["public"])
        z = weights[s] @ x.T
        picks = {arm: np.argmax(z[:, i], axis=1).tolist() for i, arm in enumerate(arms)}
        picks["rate"] = [anchor] * len(z)
        frozen.append({"id": f["task"], "stream": s, "d": q["public"]["difficulty"], "picks": picks, "fork": digest(f)})
    require(len(frozen) == len({r["id"] for r in frozen}) == (8 if small else 2304), "coverage")
    write_json(root / "decisions.json", frozen)
    return {"seal": digest(frozen), "count": len(frozen)}


def grade(root, tasks, frozen, small, *, evaluate=stats.compare):
    module, game = cohort.pinned()
    bench = module.FarmBenchmark([0])
    rows = []
    hashes = []
    for t, r in zip(tasks, frozen, strict=True):
        v = public(game, t)
        f, _, anchor = event(v)
        require(
            r["id"] == t["task_id"] and digest(f) == r["fork"] and set(r["picks"]["rate"]) == {anchor},
            "different menus",
        )
        results, ids = zip(*(verify(bench, t, v, f, j, anchor) for j in range(len(f["options"]))), strict=True)
        rows.append({**{k: r[k] for k in ("stream", "d", "id", "picks")}, "outcomes": list(results)})
        hashes.append(list(ids))
    write_json(root / "rows.json", rows)
    write_json(root / "hashes.json", hashes)
    if not small:
        write_json(root / "result.json", evaluate(rows))
    return {"n": len(rows), "plays": sum(len(k) for k in hashes)}


def execute(cfg, *, prepare=data.prepare, train=practice, select=choose, score=grade):
    base = Path(cfg.root).resolve()
    mode = cfg.mode
    small = mode == "smoke"
    stage = cfg.stage
    root = base / mode
    out = root / stage
    start = time.monotonic()
    require(
        cfg.seed == 0
        and cfg.wandb.mode == "disabled"
        and mode in ("smoke", "trial")
        and stage in STAGES
        and os.environ["OMP_NUM_THREADS"] == "1",
        "configuration",
    )
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(not subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT), "dirty")
    if not small:
        gate = read(base / "smoke/grade/receipt.json")
        require(gate["passed"] and gate["git"] == git and gate["result"]["n"] == 8, "smoke")
    past = {}
    prev = None
    for name in STAGES[: STAGES.index(stage)]:
        r = read(root / name / "receipt.json")
        require(
            r["previous"] == prev
            and r["git"] == git
            and r["config"]["mode"] == mode
            and r["config"]["stage"] == name
            and r["passed"],
            "chain",
        )
        past[name] = r
        prev = digest(r)
    if prev:
        require(os.environ["PRIOR"] == prev, "previous seal")

    def artifact(name, filename):
        path = root / name / filename
        require(filehash(path) == past[name]["files"][filename], "corrupt payload")
        return path

    out.mkdir(exist_ok=False, parents=True)
    if stage == "prepare":
        result = prepare(out, mode)
    elif stage == "practice":
        result = train(out, read(artifact("prepare", "train.json")), small)
    elif stage == "choose":
        result = select(
            out,
            read(artifact("prepare", "questions.json")),
            np.load(artifact("practice", "readers.npy"), allow_pickle=False),
            small,
        )
    else:
        frozen = read(artifact("choose", "decisions.json"))
        require(digest(frozen) == past["choose"]["result"]["seal"], "unsealed")
        result = score(out, read(artifact("prepare", "exam.json")), frozen, small)
    r = {
        "previous": prev,
        "git": git,
        "pin": cohort.farm.PIN,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "seconds": time.monotonic() - start,
        "passed": True,
        "result": result,
        "files": {f.name: filehash(f) for f in out.iterdir() if f.is_file()},
    }
    write_json(out / "receipt.json", r)
    print(mode, stage, round(r["seconds"], 2), result, flush=True)


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="committee")
def main(cfg):
    execute(cfg)


if __name__ == "__main__":
    main()
