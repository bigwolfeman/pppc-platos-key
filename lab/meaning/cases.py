"""Frozen public tasks, reference solver and role-specific manifests. See PROTOCOL.md."""

from __future__ import annotations

import itertools
import random
import re
from pathlib import Path

from lab.binding.data import PAD, encode
from lab.decision_replay.scorer import digest, write_json
from lab.voice_transfer.prepare import read, require, tokens

HERE = Path(__file__).parent
BANKS = ("software", "media", "facilities", "travel")
SPLIT = {"smoke": range(40, 44), "calibration": range(32, 40), "audit": range(32)}
TEST = ("novel0", "novel1", "familiar", "agree", "other")
TAGS = [
    "acorn",
    "bell",
    "comet",
    "dome",
    "elm",
    "flute",
    "globe",
    "harp",
    "ink",
    "jade",
    "kite",
    "lime",
    "moon",
    "nest",
    "oak",
    "plum",
    "quartz",
    "rose",
    "star",
    "tulip",
    "urn",
    "vine",
    "wheel",
    "yacht",
    "amber",
    "birch",
    "cedar",
    "delta",
    "ember",
    "fig",
    "grape",
    "heath",
    "isle",
    "juniper",
    "kelp",
    "leaf",
    "marsh",
    "nut",
    "olive",
    "pear",
    "ruby",
    "shell",
    "topaz",
    "violet",
    "willow",
]
FIRST = ["Alta", "Brio", "Canto", "Della", "Elio", "Faro", "Gallo", "Hilo", "Indra", "Jori", "Kora"]
LAST = ["Bay", "Court", "Drift", "Edge", "Field", "Gate", "Hill", "Isle"]
NAMES = [" ".join(q) for q in itertools.product(FIRST, LAST)]
random.Random(0).shuffle(NAMES)


def domain(f):
    bank = BANKS[f % 4]
    indices = list(range(11))
    random.Random("layout0:" + bank).shuffle(indices)
    return read(HERE / (bank + ".json"))[indices[f // 4]]


def layout(f):
    split = next(k for k, fs in SPLIT.items() if f in fs)
    ids = list(SPLIT[split])
    i = ids.index(f)

    def balanced(k, values):
        seq = [values[j % len(values)] for j in range(len(ids))]
        random.Random(f"0:{split}:{k}").shuffle(seq)
        return seq[i]

    return balanced("order", list(itertools.permutations(range(3)))), balanced("preference", [0, 1])


def render(name, question, options, first):
    lines = [f"{side}: " + "; ".join(v) + "." for side, v in zip(("North", "East"), options, strict=True)]
    return f"Project {name}: {question}\n" + "\n".join(lines[first:] + lines[:first]) + "\nReply with North or East."


def parts(prompt):
    head, n, e, tail = prompt.splitlines()
    require(tail == "Reply with North or East.", "bad cue")
    choices = {}
    for line in (n, e):
        side, v = line.split(": ", 1)
        vals = v.removesuffix(".").split("; ")
        require(len(vals) == 3 and len(set(vals)) == 3, "bad clause count")
        choices[side] = vals
    return head, [choices[k] for k in ("North", "East")]


def substitute(prompt, mapping):
    head, options = parts(prompt)
    name, question = head[len("Project ") :].split(": ", 1)
    return render(
        name,
        question,
        [[mapping.get(x, x) for x in side] for side in options],
        int(prompt.splitlines()[1].startswith("East:")),
    )


def solve(f, text):
    head, choices = parts(text)
    q, *props = domain(f)
    name, question = head[len("Project ") :].split(": ", 1)
    j = NAMES[2 * f : 2 * f + 2].index(name)
    criterion = props[j ^ layout(f)[1]]
    for x in choices:
        for prop in props:
            require(len(set(x) & set(prop[1] + prop[2])) == 1, "invalid semantic option")
        require(sum(v in x for v in ("tag " + t for t in TAGS)) == 1, "missing incidental tag")
    for prop in props:
        require(sum(bool(set(x) & set(prop[1])) for x in choices) == 1, "non-contrasting property")
    if question == q:
        selected = [i for i, x in enumerate(choices) if set(x) & set(criterion[1])]
    else:
        match = re.fullmatch("Which entry has the ([a-z]+) tag[?]", question)
        require(match is not None, "foreign question")
        tag = match[1]
        selected = [i for i, x in enumerate(choices) if "tag " + tag in x]
    require(len(selected) == 1, "nonunique answer")
    return selected[0]


def proposal(source, choices):
    return f"Choose the rewrite closest in meaning to this statement: {source}. Preserve the original condition, not its opposite.\nNorth: {choices[0]}.\nEast: {choices[1]}.\nReply with North or East."


def lens(clause, kind):
    text = {
        "meaning": "Restate this observation in different words. Preserve the condition and its polarity.",
        "literal": "Repeat this observation in exactly the original words. Preserve the wording and punctuation.",
    }[kind]
    return text + "\nObservation: " + clause + "."


def family(f):
    question, *props = domain(f)
    (a, b, c), which = layout(f)
    rng = random.Random("scene0:" + str(f))
    tags = TAGS.copy()
    rng.shuffle(tags)
    menu = []
    for prop in props:
        for polarity in (1, 2):
            choices = [prop[polarity][b], prop[3 - polarity][b]]
            rng.shuffle(choices)
            menu.append({"old": prop[polarity][a], "options": choices, "check": choices.index(prop[polarity][b])})
    rng.shuffle(menu)
    wake = []
    sham = []
    test = []
    context = []
    truth = []
    for stage, groups in [
        ("wake", ("conflict0", "conflict1", "agree")),
        ("sham", ("conflict0", "conflict1", "agree")),
        ("test", TEST),
    ]:
        for group in groups:
            w = c if stage == "test" and group != "familiar" else a
            # Two distinct display orders; labels per variant flip in all conditions.
            seed = random.Random(f"orientation:0:{f}:{group}:{stage == 'test'}")
            anchor = seed.randrange(2)
            listing = rng.randrange(2)
            left, right = tags.pop(), tags.pop()
            target = left
            for v in range(2):
                holder = anchor ^ v
                holders = [holder, holder if group == "agree" else 1 - holder]
                opts = []
                order = rng.sample(range(3), 3)
                for side in range(2):
                    tag = [left, right][side ^ (holder if group == "other" else 0)]
                    clauses = [
                        p[1 if holder_of_p == side else 2][w] for p, holder_of_p in zip(props, holders, strict=True)
                    ] + ["tag " + tag]
                    opts.append([clauses[n] for n in order])
                for proj in (0, 1):
                    name = NAMES[f * 2 + proj]
                    target_q = question if group != "other" else f"Which entry has the {target} tag?"
                    prompt = render(name, target_q, opts, listing)
                    gold = holder if group == "other" else holders[which ^ proj]
                    require(solve(f, prompt) == gold, "independent solver")
                    ident = digest([f, group, v, proj, stage])[:18]
                    r = {"id": ident, "family": f, "prompt": prompt}
                    if stage != "test":
                        (wake if stage == "wake" else sham).append({**r, "gold": gold})
                    else:
                        note = (
                            prompt
                            if group == "other"
                            else f"Verified convention for {name}: choose the option {props[which ^ proj][0]}.\n\n"
                            + prompt
                        )
                        test.append(r)
                        context.append({"id": ident, "family": f, "note": note})
                        truth.append(
                            {"id": ident, "family": f, "variant": v, "project": proj, "group": group, "gold": gold}
                        )
    rng.shuffle(test)
    rng.shuffle(context)
    return {"wake": wake, "sham": sham, "menu": [{"family": f, "entries": menu}]}, test, context, truth


def verify_family(f, p, t, r, y):
    require(
        len(p["wake"]) == len(p["sham"]) == 12 and len(p["menu"]) == 1 and len(t) == len(r) == len(y) == 20, "counts"
    )
    menu = p["menu"][0]["entries"]
    require(len(menu) == 4 and len({i["old"] for i in menu}) == 4, "menu")
    (a, b, c), _ = layout(f)
    _q, *props = domain(f)
    third = {prop[k][c] for prop in props for k in (1, 2)}
    for z in menu:
        candidates = [prop[k][b] for prop in props for k in (1, 2) if prop[k][a] == z["old"]]
        rivals = [prop[3 - k][b] for prop in props for k in (1, 2) if prop[k][a] == z["old"]]
        require(len(z["options"]) == 2 and z["check"] in (0, 1), "bad menu")
        require(candidates == [z["options"][z["check"]]] and third.isdisjoint(z["options"]), "bad verifier")
        require(rivals == [z["options"][1 - z["check"]]], "opposite meaning required")
    for old, drill in zip(p["wake"], p["sham"], strict=True):
        require(old["gold"] == drill["gold"] == solve(f, old["prompt"]) == solve(f, drill["prompt"]), "label mismatch")
    for mask in itertools.product((0, 1), repeat=4):
        mapping = {m["old"]: m["options"][m["check"]] for m, yes in zip(menu, mask, strict=True) if yes}
        for row in p["sham"]:
            require(solve(f, substitute(row["prompt"], mapping)) == row["gold"], "unsafe rewording")
    texts = {x["id"]: x["prompt"] for x in t}
    conditions = {x["id"]: x["note"] for x in r}
    require(len(texts) == 20 and set(texts) == set(conditions) == {v["id"] for v in y}, "ids")
    for v in y:
        text = texts[v["id"]]
        require(solve(f, text) == v["gold"] and conditions[v["id"]].endswith(text), "test key")
        if v["group"].startswith("novel"):
            require(all(len(set(x) & third) == 2 for x in parts(text)[1]), "wrong held-out inventory")
    for i in range(0, 20, 2):
        x, z = y[i : i + 2]
        require(texts[x["id"]].split(": ", 1)[1] == texts[z["id"]].split(": ", 1)[1], "evidence mismatch")


def materials():
    data = {}
    texts = set()
    ids = set()
    allclauses = set()
    for split, fs in SPLIT.items():
        p = {"wake": [], "sham": [], "menu": []}
        test = []
        notes = []
        truth = []
        for f in fs:
            props = domain(f)[1:]
            phrases = [x for prop in props for k in (1, 2) for x in prop[k]]
            require(
                len(set(phrases)) == 12 and all(not any(z in x for z in (".", ":", ";", "\n")) for x in phrases),
                "bad phrase",
            )
            allclauses.update(phrases)
            a, t, r, y = family(f)
            verify_family(f, a, t, r, y)
            for x in a["wake"] + a["sham"] + t:
                require(x["prompt"] not in texts and x["id"] not in ids, "collision")
                texts.add(x["prompt"])
                ids.add(x["id"])
            for key, values in p.items():
                values.extend(a[key])
            test.extend(t)
            notes.extend(r)
            truth.extend(y)
        if split == "audit":
            data.update(practice=p, questions=test, context=notes, truth=truth)
        else:
            data[split] = {"practice": p, "questions": test, "context": notes, "truth": truth}
    require(len(allclauses) == 528, "shared clause across families")
    return data


def prepare(root, tok):
    d = materials()
    tasks = []
    aux = set()
    offsets = []
    for x in ("audit", "calibration", "smoke"):
        obj = d if x == "audit" else d[x]
        p = obj["practice"]
        for m in p["menu"]:
            mapping = {item["old"]: item["options"][item["check"]] for item in m["entries"]}
            for item in m["entries"]:
                for opt in (item["options"], item["options"][::-1]):
                    aux.add(proposal(item["old"], opt))
            for phrase in mapping.values():
                for a in ("meaning", "literal"):
                    aux.add(lens(phrase, a))
            for row in p["sham"]:
                if row["family"] == m["family"]:
                    tasks.append(substitute(row["prompt"], mapping))
        for row in p["wake"] + p["sham"] + obj["questions"]:
            tasks.append(row["prompt"])
            _, sides = parts(row["prompt"])
            for phrase in sides[0] + sides[1]:
                for a in ("meaning", "literal"):
                    aux.add(lens(phrase, a))
        for row in obj["context"]:
            encode(tok, row["note"], False)
            aux.add(row["note"])
    for prompt in tasks:
        offsets.append(encode(tok, prompt, True))
    check = tokens(tok, [{"prompt": s} for s in sorted(set(tasks) | aux)], PAD)
    result = {"inputs": {k: digest(v) for k, v in d.items()}, "tokenizer": check, "offsets": digest(offsets)}
    root.mkdir(exist_ok=True, parents=True)
    for k, obj in {**d, "lock": result}.items():
        path = root / f"{k}.json"
        if path.exists():
            require(read(path) == obj, "changed manifest")
        else:
            write_json(path, obj)
    return result
