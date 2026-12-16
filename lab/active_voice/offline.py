"""Only the teacher and the final examiner run simulations. The selector and published reader may differ."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from lab.committee import run as base
from lab.decision_replay.scorer import digest, write_json
from lab.farm_search import cohort
from lab.farm_search.run import filehash
from lab.farm_voice.actor import questions
from lab.farm_voice.offline import load_role
from lab.voice_transfer.prepare import read, require

from .dual import ARMS, Agent
from .run import BASE, HERE

SPACES = ("numeric", "qwen")
SELECTORS = {
    "uniform": ("numeric", "uniform"),
    **{space + "_" + arm: (space, arm) for space in SPACES for arm in ARMS if arm != "uniform"},
}
KEYS = [name + "__" + reader for name in SELECTORS for reader in SPACES]


def inputs(root, src, meta, info, role):
    forks = load_role(root, info, role)
    path = src / (role + ".pt")
    require(
        filehash(path) == meta["files"][path.name] and digest(questions(forks)) == meta["roles"][role]["inputs"],
        "bank order",
    )
    x = torch.load(path, weights_only=True, map_location="cpu").float().numpy()
    n = [len(f["options"]) for f in forks]
    require(len(x) == sum(n) and np.isfinite(x).all(), "bank shape")
    return forks, {
        "qwen": np.split(x, np.cumsum(n)[:-1]),
        "numeric": [np.array([o["features"] for o in f["options"]]) for f in forks],
    }


def fit(root, info, forks, features, small):
    n = 1 if small else 32
    steps = 4 if small else 8
    tasks = load_role(root, info, "practice-private")
    mod, game = cohort.pinned()
    bench = mod.FarmBenchmark([0])
    weights = {}
    feedback = []
    calls = 0
    require(len(forks) == len(tasks) == n * steps * 8, "training coverage")
    with (root / "requests.jsonl").open("x") as journal:
        for s in range(n):
            # One full model per reader space trained from the same events chosen by the selector.
            agents = {
                (name, r): Agent(arm if r == source else "uniform", s + 48, features[r][0].shape[1])
                for name, (source, arm) in SELECTORS.items()
                for r in SPACES
            }
            for e in range(steps):
                start = (s * steps + e) * 8
                diff = {r: np.stack([x[1].astype("d") - x[0] for x in features[r][start : start + 8]]) for r in SPACES}
                chosen = {name: agents[name, source].choose(diff[source], e) for name, (source, _) in SELECTORS.items()}
                req = {"stream": s, "event": e, "chosen": chosen}
                journal.write(json.dumps(req, sort_keys=True) + "\n")
                journal.flush()
                observed = {}
                for j in sorted(set(chosen.values())):
                    i = start + j
                    f = forks[i]
                    t = tasks[i]
                    v = base.public(game, t)
                    original, _, anchor = base.event(v)
                    pair = f["indices"]
                    require(
                        f["task"] == t["task_id"]
                        and pair[0] == anchor
                        and pair[0] != pair[1]
                        and [original["options"][k] for k in pair] == f["options"],
                        "branch identity",
                    )
                    obs = [base.verify(bench, t, v, original, k, anchor) for k in pair]
                    calls += 2
                    observed[j] = [u["profit"] for u, h in obs]
                    feedback.append(
                        {
                            "request": digest(req),
                            "stream": s,
                            "event": e,
                            "j": j,
                            "profits": observed[j],
                            "plans": [h for u, h in obs],
                        }
                    )
                for name, j in chosen.items():
                    for r in SPACES:
                        require(
                            agents[name, r].teach(features[r][start + j], observed[j], e, verified=True) == 1,
                            "missed update",
                        )
                if e + 1 in (4, 8):
                    for (name, r), agent in agents.items():
                        require(agent.count == e + 1, "clock")
                        weights[f"{s}_{e + 1}_{name}__{r}"] = agent.reader().w
    path = root / "readers.npz"
    np.savez(path, **weights)
    with np.load(path, allow_pickle=False) as w:
        require(all(np.array_equal(w[k], v) for k, v in weights.items()), "restart")
    write_json(root / "feedback.json", feedback)
    return {
        "weights": filehash(path),
        "plays": calls,
        "bytes": path.stat().st_size,
        "logical_per_selector": n * steps * 2,
        "requests": filehash(root / "requests.jsonl"),
        "feedback": digest(feedback),
    }


def choose(root, forks, x, small, seal):
    path = root / "readers.npz"
    require(filehash(path) == seal, "wrong checkpoint")
    with np.load(path, allow_pickle=False) as f:
        w = dict(f)
    frozen = []
    checkpoints = [4] if small else [4, 8]
    require(len(forks) == (4 if small else 512), "test count")
    for i, fork in enumerate(forks):
        s = i // 16
        ids = {}
        prior = [o["prior"] for o in fork["options"]]
        ids["rate"] = [int(np.argmax(prior))] * len(checkpoints)
        for name in KEYS:
            r = name.split("__")[-1]
            scores = x[r][i] @ np.stack([w[f"{s}_{c}_{name}"] for c in checkpoints]).T
            require(np.isfinite(scores).all(), "nonfinite")
            ids[name] = np.argmax(scores, axis=0).tolist()
        frozen.append({"id": fork["task"], "stream": s, "d": 5, "picks": ids, "fork": digest(fork)})
    write_json(root / "decisions.json", frozen)
    return {"seal": digest(frozen), "n": len(frozen)}


def compare(rows):
    require(
        len(rows) == len({t["id"] for t in rows}) == 512
        and all(
            t["d"] == 5
            and set(t["picks"]) == set(KEYS) | {"rate"}
            and all(len(v) == 2 and min(v) >= 0 and max(v) < len(t["outcomes"]) for v in t["picks"].values())
            and all(o["status"] == "completed" for o in t["outcomes"])
            for t in rows
        ),
        "coverage",
    )
    rows = sorted(rows, key=lambda t: (t["stream"], t["id"]))
    require([t["stream"] for t in rows] == [s for s in range(32) for _ in range(16)], "stream count")
    draws = np.random.default_rng(0).integers(0, 32, (10000, 32))
    out = {}
    for i, c in enumerate((4, 8)):
        choice = {a: [r["picks"][a][i] for r in rows] for a in [*KEYS, "rate"]}
        choice["oracle"] = [int(np.argmax([z["score"] for z in r["outcomes"]])) for r in rows]
        scores = {}
        arms = {}
        for a, picks in choice.items():
            z = [r["outcomes"][p] for r, p in zip(rows, picks, strict=True)]
            scores[a] = np.array([v["score"] for v in z])
            arms[a] = {
                "mean": float(scores[a].mean()),
                "profit": float(np.mean([v["profit"] for v in z])),
                "success": sum(v["success"] for v in z),
                "best": sum(
                    v["score"] == r["outcomes"][j]["score"] for r, j, v in zip(rows, choice["oracle"], z, strict=True)
                ),
            }
        contrasts = {}
        for a in KEYS:
            name, r = a.split("__")
            others = ["uniform__" + r, "rate"]
            if r == "qwen":
                others.append(name + "__numeric")
            if name.startswith("qwen_"):
                others.append(name.replace("qwen_", "numeric_") + "__" + r)
            for b in others:
                if b == a:
                    continue
                d = scores[a] - scores[b]
                streams = d.reshape(32, 16).mean(1)
                contrasts[a + "-vs-" + b] = {
                    "mean": float(d.mean()),
                    "ci": np.percentile(streams[draws].mean(1), [2.5, 97.5]).tolist(),
                    "better": int(sum(d > 0)),
                    "worse": int(sum(d < 0)),
                    "tie": int(sum(d == 0)),
                    "streams": streams.tolist(),
                }
        out[str(c)] = {"arms": arms, "contrasts": contrasts}
    return out


def operate(basepath, mode, stage, fixture=False):
    small = mode == "smoke"
    phase = "smoke" if small else "capture"
    root = basepath / mode
    job = basepath / "gpujob"
    src = job / "farm_voice" / phase
    meta = read(src / "manifest.json")
    info = read(HERE / "lock.json")[phase]
    prev = None
    st = time.monotonic()
    require(
        meta["bank"] == info["bank"] and meta["passed"] and not (root / (stage + "-receipt.json")).exists(), "stage"
    )
    if not fixture:
        require(
            meta["git"] == (job / "sha").read_text().strip()
            and meta["parent"] == BASE
            and meta == read(job / (phase + "-seal.json")),
            "feature seal",
        )
        if not small:
            require(
                meta["previous"] == digest(read(job / "smoke-seal.json"))
                and read(basepath / "smoke/grade-receipt.json")["result"]["n"] == 4,
                "smoke",
            )
    if stage == "fit":
        result = fit(root, info, *inputs(root, src, meta, info, "practice"), small)
    else:
        last = read(root / ("fit-receipt.json" if stage == "choose" else "choose-receipt.json"))
        prev = digest(last)
        require(prev == os.environ["PRIOR"] and last["bank"] == digest(meta), "earlier stage")
        if stage == "choose":
            result = choose(root, *inputs(root, src, meta, info, "audit"), small, last["result"]["weights"])
        else:
            frozen = read(root / "decisions.json")
            require(stage == "grade" and digest(frozen) == last["result"]["seal"], "unsealed choices")
            result = base.grade(root, load_role(root, info, "audit-private"), frozen, small, evaluate=compare)
    receipt = {
        "stage": stage,
        "bank": digest(meta),
        "previous": prev,
        "seconds": time.monotonic() - st,
        "result": result,
    }
    write_json(root / (stage + "-receipt.json"), receipt)
    print(stage, result, round(receipt["seconds"], 2), digest(receipt))


if __name__ == "__main__":
    operate(Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:] == ["fixture"])
