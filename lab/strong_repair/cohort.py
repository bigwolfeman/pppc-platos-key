"""Allocate new public Farm catalogs in seeds 820000-829999 only, disjoint from every earlier registered set."""

import random

from lab.decision_replay.scorer import digest
from lab.farm_search import cohort as base
from lab.voice_transfer.prepare import read, require

HERE = base.HERE.parent / "strong_repair"
LO, HI = 820000, 830000
# (mode, block, difficulty, first seed, tasks). Practice is half d3, half d5; holdouts are scored separately.
BLOCKS = [
    ("smoke", "practice3", 3, 820000, 2),
    ("smoke", "practice5", 5, 821000, 2),
    ("smoke", "test3", 3, 826000, 2),
    ("smoke", "test5", 5, 827000, 2),
    ("trial", "practice3", 3, 822000, 32),
    ("trial", "practice5", 5, 823000, 32),
    ("trial", "test3", 3, 824000, 64),
    ("trial", "test5", 5, 825000, 128),
]


def allocate():
    farm = base.farm
    crops = list(read(farm.UPSTREAM / "benches/farm/crop_data.json"))

    def key(d, s):
        return digest(sorted(random.Random(s).sample(crops, 2 * d + 2)))

    used = {k for group in read(base.HERE / "split.json").values() for _, _, k in group}
    challenge = read(base.ROOT / "lab/farm_challenge/split.json")
    used.update(k for mode in challenge.values() for seq in mode.values() for _, k in seq)
    manifest = read(base.ROOT / "ignored/experiment-artifacts/field-cb785bc/official.json")
    require(digest(manifest) == read(base.ROOT / "lab/field_views/lock.json")["manifest"], "manifest")
    used.update(
        digest(sorted(t["task"]["available_crops"]))
        for t in manifest["training"] + manifest["holdout"]
        if t["game"] == "farm"
    )
    for start, end in [(41000, 42002), (51000, 54000), (900000, 900200), (950000, 951001)]:
        for s in range(start, end):
            used.update(key(d, s) for d in (3, 5))
    out = {}
    for mode, name, d, first, n in BLOCKS:
        seq = []
        for s in range(first, first + 3 * n):
            require(LO <= s < HI, "outside reserved seeds")
            k = key(d, s)
            if k not in used:
                used.add(k)
                seq.append([s, d, k])
            if len(seq) == n:
                break
        require(len(seq) == n, "split size")
        out.setdefault(mode, {})[name] = seq
    return out


def make(mode, names):
    bench, game = base.pinned()
    plan = allocate()
    require(plan == read(HERE / "split.json"), "allocation drift")
    tasks, public = [], []
    for name in names:
        seq = plan[mode][name]
        seeds, dims, keys = zip(*seq, strict=True)
        block = bench.FarmBenchmark(list(seeds)).construct(dims[0])
        require(len(block) == len(seeds), "count")
        for t, k in zip(block, keys, strict=True):
            v = base.farm.parse_prompt(game.build_prompt(t))
            require(digest(sorted(v["available_crops"])) == k, "catalog")
            tasks.append(t)
            public.append(v)
    return tasks, public
