"""Generate ungraded slates from a fresh, disjoint schedule. See PROTOCOL.md."""

import sys
from pathlib import Path

import numpy as np

from lab.committee import data
from lab.committee.run import event, public
from lab.decision_replay.scorer import digest, write_json
from lab.farm_voice.actor import questions
from lab.voice_transfer.prepare import read, require

HERE = Path(__file__).parent


def allocate():
    prior = [
        read(HERE.parent / name / "split.json")
        for name in ("committee", "close_call", "latent_dynamics", "active_voice")
    ]
    used = {k for study in prior for mode in study.values() for seq in mode.values() for _, k in seq}
    raw = data.allocate([("practice", 3, 10100000, 8, 11), ("audit", 5, 10200000, 4, 22)], used)
    return {
        "smoke": raw["smoke"],
        "trial": {"practice": raw["trial"]["practice"][:256], "audit": raw["trial"]["audit"][:512]},
    }


def build(base, mode):
    plan = read(HERE / "split.json")
    require(allocate() == plan, "changed allocation")
    module, game = data.cohort.pinned()
    db = {}
    bank = {}
    root = base / mode
    root.mkdir(exist_ok=False)
    for role, d in [("practice", 3), ("audit", 5)]:
        seeds, keys = zip(*plan[mode][role], strict=True)
        tasks = module.FarmBenchmark(seeds).construct(d)
        forks = []
        for i, (t, k) in enumerate(zip(tasks, keys, strict=True)):
            v = public(game, t)
            require(digest(sorted(v["available_crops"])) == k, "wrong identity")
            f, x, a = event(v)
            require(len(x) >= 2, "no alternative")
            if role == "practice":
                s, e = divmod(i, 8)
                choices = [j for j in range(len(x)) if j != a]
                j = int(np.random.default_rng(np.random.SeedSequence([0, s, e])).choice(choices))
                pair = [a, j]
                f = {**f, "indices": pair, "options": [f["options"][u] for u in pair]}
            forks.append(f)
        db[role] = forks
        db[role + "-private"] = tasks
        bank[role] = questions(forks)
        require(len(bank[role]) == sum(len(f["options"]) for f in forks), "duplicate")
    require(not {r["id"] for r in bank["practice"]} & {r["id"] for r in bank["audit"]}, "overlap")
    for k, v in db.items():
        write_json(root / (k + ".json"), v)
    write_json(root / "bank.json", bank)
    info = {"bank": digest(bank), "hashes": {k: digest(v) for k, v in db.items()}}
    write_json(base / (mode + "-info.json"), info)
    print(mode, {k: len(v) for k, v in bank.items()})


if __name__ == "__main__":
    build(Path(sys.argv[1]), sys.argv[2])
