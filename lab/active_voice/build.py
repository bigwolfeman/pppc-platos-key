"""Expose prompts only; keep simulator state strictly on the controller. See PROTOCOL.md."""

import sys
from pathlib import Path

from lab.close_call.run import nominate
from lab.committee.run import event, public
from lab.decision_replay.scorer import digest, write_json
from lab.farm_search import cohort
from lab.farm_voice.actor import questions
from lab.voice_transfer.prepare import read, require

from .split import HERE, allocate


def build(base, mode):
    module, game = cohort.pinned()
    root = base / mode
    plan = read(HERE / "split.json")
    require(plan == allocate()[1], "cohort changed")
    small = mode == "smoke"
    require(small or mode == "trial", "mode")
    root.mkdir(parents=True, exist_ok=False)
    db = {}
    bank = {}
    ids = set()
    for role, k, d in [("practice", "train", 3), ("audit", "hard", 5)]:
        seeds, keys = zip(*plan[mode][k], strict=True)
        tasks = module.FarmBenchmark(seeds).construct(d)
        forks = []
        for t, key in zip(tasks, keys, strict=True):
            v = public(game, t)
            require(t["task_id"] not in ids and digest(sorted(v["available_crops"])) == key, "id")
            ids.add(t["task_id"])
            f, _, _ = event(v)
            forks.append(f)
        db[role + "-private"] = tasks
        if role == "practice":
            selected = []
            for start in range(0, len(forks), 8):
                block = forks[start : start + 8]
                s, e = divmod(start // 8, 8)
                menus = [[o["prior"] for o in f["options"]] for f in block]
                a = [x.index(max(x)) for x in menus]
                b = nominate(menus, a, s + 24, e)
                for f, i, j in zip(block, a, b, strict=True):
                    require(i != j, "missing rival")
                    selected.append({**f, "indices": [i, j], "options": [f["options"][i], f["options"][j]]})
            forks = selected
        db[role] = forks
        bank[role] = questions(forks)
        require(len(bank[role]) == sum(len(f["options"]) for f in forks), "ambiguous prompt")
    require(not {r["id"] for r in bank["practice"]} & {r["id"] for r in bank["audit"]}, "role overlap")
    for k, v in db.items():
        write_json(root / (k + ".json"), v)
    write_json(root / "bank.json", bank)
    info = {"bank": digest(bank), "hashes": {k: digest(v) for k, v in db.items()}}
    write_json(base / (mode + "-info.json"), info)
    print(mode, {k: len(v) for k, v in bank.items()}, info)


if __name__ == "__main__":
    build(Path(sys.argv[1]), sys.argv[2])
