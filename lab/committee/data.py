"""Controller-only cohort construction. See PROTOCOL.md; only ungraded prompt banks leave the local host."""

import random
from pathlib import Path

from lab.decision_replay.scorer import digest, write_json
from lab.farm_challenge import run as challenge
from lab.farm_search import cohort
from lab.farm_voice import actor
from lab.voice_transfer.prepare import read, require

HERE = Path(__file__).parent
BLOCKS = [("train", 3, 9000000, 32, 256), ("standard", 3, 9100000, 4, 32), ("hard", 5, 9200000, 4, 64)]


def allocate(blocks=BLOCKS, excluded=()):
    crops = list(read(cohort.farm.UPSTREAM / "benches/farm/crop_data.json"))

    def key(d, s):
        return digest(sorted(random.Random(s).sample(crops, 2 * d + 2)))

    used = {k for group in read(cohort.HERE / "split.json").values() for _, _, k in group}
    used.update(k for mode in read(challenge.HERE / "split.json").values() for group in mode.values() for _, k in group)
    used.update(k for group in read(cohort.ROOT / "lab/farm_voice/split.json").values() for _, k in group)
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
    used.update(k for group in read(cohort.ROOT / "lab/one_dream/split.json").values() for _, k in group)
    used.update(excluded)
    out = {"smoke": {}, "trial": {}}
    for name, d, start, small, large in blocks:
        seq = []
        for s in range(start, start + 90000):
            k = key(d, s)
            if k in used:
                continue
            used.add(k)
            seq.append([s, k])
            if len(seq) == small + 24 * large:
                break
        require(len(seq) == small + 24 * large, "not enough unique sets")
        out["smoke"][name] = seq[:small]
        out["trial"][name] = seq[small:]
    return out


def prepare(out, mode, *, blocks=BLOCKS, here=HERE, allocator=allocate):
    bench, game = cohort.pinned()
    plan = read(here / "split.json")
    require(allocator() == plan, "catalog drift")
    files = {"train": [], "questions": [], "exam": []}
    ids = set()
    nosignal = 0
    for name, d, _, small, large in blocks:
        seeds, keys = zip(*plan[mode][name], strict=True)
        per = small if mode == "smoke" else large
        tasks = bench.FarmBenchmark(seeds).construct(d)
        for j, (t, k) in enumerate(zip(tasks, keys, strict=True)):
            v = cohort.farm.parse_prompt(game.build_prompt(t))
            require(digest(sorted(v["available_crops"])) == k and t["task_id"] not in ids, "identity")
            ids.add(t["task_id"])
            (f,) = actor.build(v, False)
            stream = j // per
            if name == "train":
                require(len(f["options"]) >= 2, "replace single-option training case before measurement")
                files["train"].append({"stream": stream, "task": t})
            else:
                nosignal += int(len(f["options"]) < 2)
                files["questions"].append({"stream": stream, "public": v})
                files["exam"].append(t)
    for name, v in files.items():
        write_json(out / (name + ".json"), v)
    return {"counts": {k: len(v) for k, v in files.items()}, "no_choice_audit": nosignal, "split": digest(plan)}
