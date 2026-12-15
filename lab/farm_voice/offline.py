"""One CPU role per invocation, hashed outputs across restart. Only grade opens audit simulator tasks."""

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from lab.decision_replay.scorer import digest, write_json
from lab.farm_search import cohort
from lab.farm_search.run import filehash
from lab.voice_transfer.prepare import read, require

from . import actor, readout, stats
from .data import HERE


def load_role(root, info, name):
    v = read(root / (name + ".json"))
    require(digest(v) == info["hashes"][name], "drift: " + name)
    return v


def features(root, info, role, folder, manifest):
    f = load_role(root, info, role)
    p = folder / (role + ".pt")
    require(filehash(p) == manifest["files"][p.name], "feature mismatch")
    require(digest(actor.questions(f)) == manifest["roles"][role]["inputs"], "order mismatch")
    return f, readout.design(f, torch.load(p, map_location="cpu", weights_only=True))


def predict(forks, features, weights):
    scores = readout.score(features, weights)
    require(set(scores) == set(stats.ARMS), "arms")
    start = 0
    frozen = []
    for f in forks:
        end = start + len(f["options"])
        frozen.append(
            {"id": f["task"], "fork": f["id"], "scores": {k: v[start:end].tolist() for k, v in scores.items()}}
        )
        start = end
    require(all(len(v) == start for v in scores.values()), "size")
    return frozen


def grade(root, info, frozen, small):
    tasks = load_role(root, info, "private")
    forks = load_role(root, info, "audit")
    bench, game = cohort.pinned()
    grader = bench.FarmBenchmark([0])
    rows = []
    plans = {}
    for t, f, r in zip(tasks, forks, frozen, strict=True):
        v = cohort.farm.parse_prompt(game.build_prompt(t))
        require(actor.build(v, False) == [f] and t["task_id"] == r["id"] and f["id"] == r["fork"], "role mismatch")
        require(
            set(r["scores"]) == set(stats.ARMS)
            and all(len(x) == len(f["options"]) and np.isfinite(x).all() for x in r["scores"].values()),
            "incomplete choices",
        )
        choices = [actor.body(v, f, j) for j in range(len(f["options"]))]
        outcomes = [cohort.execute(grader, t, *choice) for choice in choices]
        plans[r["id"]] = [p for p, _ in choices]
        rows.append(
            {
                "id": r["id"],
                "difficulty": v["difficulty"],
                "crops": [o["crop"] for o in f["options"]],
                "outcomes": outcomes,
                "scores": r["scores"],
            }
        )
    write_json(root / "plans.json", plans)
    write_json(root / "rows.json", rows)
    if not small:
        write_json(root / "result.json", stats.compare(rows))
    return {"n": len(rows), "actions": sum(len(x) for x in plans.values()), "outcomes": digest(rows)}


def operate(base, mode, stage, fixture=False):
    st = time.monotonic()
    root = base / mode
    small = mode == "smoke"
    phase = "smoke" if small else "capture"
    info = read(HERE / "lock.json")[phase]
    job = base / "gpujob"
    folder = job / "farm_voice" / phase
    manifest = read(folder / "manifest.json")
    require(manifest["mode"] == phase and manifest["passed"] and manifest["bank"] == info["bank"], "input seal")
    if not fixture:
        from .run import BASE

        require(
            manifest["parent"] == BASE
            and manifest["git"] == (job / "sha").read_text().strip()
            and manifest == read(job / (phase + "-seal.json")),
            "model seal",
        )
        if not small:
            require(manifest["previous"] == digest(read(job / "smoke-seal.json")), "smoke chain")
    ckpt = root / "weights.npz"
    prev = None
    require(not (root / (stage + "-receipt.json")).exists(), "role already complete")
    if stage == "fit":
        forks, x = features(root, info, "practice", folder, manifest)
        pairs = readout.preferences(forks, load_role(root, info, "feedback"))
        log = readout.fit(x, pairs, ckpt)
        write_json(root / "losses.json", log)
        result = {"weights": filehash(ckpt), "strict": len(pairs[0]), "bytes": ckpt.stat().st_size}
    else:
        last = read(root / ("fit-receipt.json" if stage == "choose" else "choose-receipt.json"))
        prev = digest(last)
        require(prev == os.environ["PRIOR"] and last["bank"] == digest(manifest), "stage chain")
        if stage == "choose":
            require(filehash(ckpt) == last["result"]["weights"], "checkpoint changed")
            forks, x = features(root, info, "audit", folder, manifest)
            pred = predict(forks, x, readout.load(ckpt))
            write_json(root / "frozen.json", pred)
            result = {"freeze": digest(pred), "cases": len(pred)}
        else:
            pred = read(root / "frozen.json")
            require(stage == "grade" and digest(pred) == last["result"]["freeze"], "unsealed")
            result = grade(root, info, pred, small)
    receipt = {
        "stage": stage,
        "bank": digest(manifest),
        "previous": prev,
        "seconds": time.monotonic() - st,
        "result": result,
    }
    write_json(root / (stage + "-receipt.json"), receipt)
    print(stage, result, round(receipt["seconds"], 2), digest(receipt))


if __name__ == "__main__":
    operate(Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:] == ["fixture"])
