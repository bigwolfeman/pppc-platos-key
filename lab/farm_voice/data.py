"""Controller-only cohort construction. See PROTOCOL.md; only ungraded prompt banks leave the local host."""

import random
from pathlib import Path

from lab.decision_replay.scorer import digest, write_json
from lab.farm_challenge import run as challenge
from lab.farm_search import cohort
from lab.voice_transfer.prepare import read, require

from . import actor

HERE = Path(__file__).parent
BLOCKS = [("smoke3", 3, 2), ("smoke5", 5, 2), ("practice", 3, 64), ("standard", 3, 64), ("hard", 5, 128)]


def allocate():
    crops = list(read(cohort.farm.UPSTREAM / "benches/farm/crop_data.json"))

    def key(d, s):
        return digest(sorted(random.Random(s).sample(crops, 2 * d + 2)))

    used = {k for group in read(cohort.HERE / "split.json").values() for _, _, k in group}
    used.update(k for mode in read(challenge.HERE / "split.json").values() for group in mode.values() for _, k in group)
    manifest = read(cohort.ROOT / "ignored/experiment-artifacts/field-cb785bc/official.json")
    require(digest(manifest) == read(cohort.ROOT / "lab/field_views/lock.json")["manifest"], "manifest")
    used.update(
        digest(sorted(t["task"]["available_crops"]))
        for t in manifest["training"] + manifest["holdout"]
        if t["game"] == "farm"
    )
    for start, end in [(41000, 42002), (51000, 54000), (900000, 900200), (950000, 951001), (820000, 830000)]:
        for s in range(start, end):
            used.update(key(d, s) for d in (3, 5))
    out = {}
    for j, (name, d, n) in enumerate(BLOCKS):
        start = 831000 + j * 1000
        out[name] = []
        for s in range(start, start + 1000):
            h = key(d, s)
            if h not in used:
                used.add(h)
                out[name].append([s, h])
            if len(out[name]) == n:
                break
        require(len(out[name]) == n, "capacity")
    return out


def build(root, smoke):
    bench, game = cohort.pinned()
    plan = allocate()
    require(plan == read(HERE / "split.json"), "split drift")
    practice = []
    audit = []
    private = []
    grades = {}
    grader = bench.FarmBenchmark([0])
    for group, d, _ in BLOCKS:
        if group.startswith("smoke") != smoke:
            continue
        train = group in ("smoke3", "practice")
        seeds, hashes = zip(*plan[group], strict=True)
        for t, k in zip(bench.FarmBenchmark(seeds).construct(d), hashes, strict=True):
            v = cohort.farm.parse_prompt(game.build_prompt(t))
            require(digest(sorted(v["available_crops"])) == k, "catalog")
            forks = actor.build(v, train)
            if train:
                for f in forks:
                    grades[f["id"]] = [
                        cohort.execute(grader, t, *actor.body(v, f, i)) for i in range(len(f["options"]))
                    ]
                practice.extend(forks)
            else:
                require(len(forks) == 1, "one decision only")
                audit.extend(forks)
                private.append(t)
    data = {"practice": practice, "audit": audit, "private": private, "feedback": grades}
    root.mkdir(parents=True, exist_ok=False)
    for key, v in data.items():
        write_json(root / (key + ".json"), v)
    prompts = {k: actor.questions(data[k]) for k in ("practice", "audit")}
    write_json(root / "bank.json", prompts)
    info = actor.summary(practice, audit)
    info["hashes"] = {k: digest(v) for k, v in data.items()}
    info["bank"] = digest(prompts)
    require(info["overlap_unique_prompts"] == 0 and len(grades) == len(practice), "overlap")
    return info
