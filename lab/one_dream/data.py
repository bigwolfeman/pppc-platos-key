"""Controller-only cohort construction. See PROTOCOL.md; only ungraded prompt banks leave the local host."""

import hashlib
import random
from pathlib import Path

from lab.decision_replay.scorer import digest, write_json
from lab.farm_challenge import run as challenge
from lab.farm_search import cohort
from lab.farm_voice import actor
from lab.voice_transfer.prepare import read, require

HERE = Path(__file__).parent
BLOCKS = [("smoke3", 3, 2), ("smoke5", 5, 2), ("practice", 3, 128), ("standard", 3, 64), ("hard", 5, 128)]


def allocate():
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
    out = {}
    for j, (name, d, n) in enumerate(BLOCKS):
        start = 841000 + j * 1000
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


def random_index(salt, task, n):
    seed = int(hashlib.sha256(f"0|{salt}|{task}".encode()).hexdigest(), 16)
    return random.Random(seed).randrange(n)


def assign(f):
    options = f["options"]
    order = sorted(range(len(options)), key=lambda i: -options[i]["prior"])
    anchor = order[0]
    if len(order) == 1:
        return {"anchor": anchor, "runner": anchor, "random": anchor, "coin": 0}
    rest = [i for i in range(len(options)) if i != anchor]
    return {
        "anchor": anchor,
        "runner": order[1],
        "random": rest[random_index("rival", f["task"], len(rest))],
        "coin": random_index("coin", f["task"], 2),
    }


def pack(f, a, offset, pay):
    require(a == assign(f) and set(pay) == {a[k] for k in ("anchor", "random", "runner")}, "wrong feedback set")
    indices = sorted(pay)
    small = {**f, "options": [f["options"][i] for i in indices]}
    if len(indices) == 1:
        return small, None
    record = {}
    for k in ("random", "runner"):
        i, j = a["anchor"], a[k]
        record[k] = [offset + indices.index(i), offset + indices.index(j), pay[i], pay[j]]
    record["single"] = record["random"].copy()
    record["single"][3 - a["coin"]] = None
    return small, record


def build(root, smoke):
    bench, game = cohort.pinned()
    plan = allocate()
    require(plan == read(HERE / "split.json"), "split drift")
    practice = []
    audit = []
    private = []
    grades = []
    todo = []
    assignments = []
    grader = bench.FarmBenchmark([0])
    start = 0
    for group, d, _ in BLOCKS:
        if group.startswith("smoke") != smoke:
            continue
        train = group in ("smoke3", "practice")
        seeds, hashes = zip(*plan[group], strict=True)
        for t, k in zip(bench.FarmBenchmark(seeds).construct(d), hashes, strict=True):
            v = cohort.farm.parse_prompt(game.build_prompt(t))
            require(digest(sorted(v["available_crops"])) == k, "catalog")
            (f,) = actor.build(v, False)
            if train:
                todo.append((v, f, t))
                assignments.append({"id": f["id"], **assign(f)})
            else:
                audit.append(f)
                private.append(t)
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "assignments.json", assignments)
    seal = digest(assignments)
    print("assignment seal", seal, flush=True)
    for (v, f, t), assigned in zip(todo, read(root / "assignments.json"), strict=True):
        require(f["id"] == assigned.pop("id"), "assignment drift")
        pay = {
            i: cohort.execute(grader, t, *actor.body(v, f, i))["profit"]
            for i in sorted({assigned[k] for k in ("anchor", "runner", "random")})
        }
        small, record = pack(f, assigned, start, pay)
        start += len(pay)
        practice.append(small)
        if record:
            grades.append(record)
    data = {"practice": practice, "audit": audit, "private": private, "feedback": grades, "assignments": assignments}
    for k, v in data.items():
        write_json(root / (k + ".json"), v)
    prompts = {k: actor.questions(data[k]) for k in ("practice", "audit")}
    write_json(root / "bank.json", prompts)
    info = actor.summary(practice, audit)
    info["hashes"] = {k: digest(v) for k, v in data.items()}
    info["bank"] = digest(prompts)
    require(
        info["overlap_unique_prompts"] == 0
        and len(grades) + info["practice"]["no_choice_forks"] == len(practice)
        and seal == digest(read(root / "assignments.json")),
        "integrity",
    )
    return info
